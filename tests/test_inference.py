"""Offline tests that need neither model downloads nor benchmark images."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from s2lmem.memory import MemoryBank
from s2lmem.checkpoints import MODELS, class_order, read_state, tensor_fingerprint


class InferenceTests(unittest.TestCase):
    def test_saved_class_orders(self):
        for name, spec in MODELS.items():
            with self.subTest(run=name):
                self.assertEqual(len(class_order(spec)), spec["classes"])

    def test_retrieval_against_exhaustive_search(self):
        torch.manual_seed(1993)
        for n in (32, 64):
            with self.subTest(keys_per_axis=n):
                bank = MemoryBank(width=8, n=n)
                torch.nn.init.normal_(bank.keys)
                tokens = torch.randn(4, 8)
                scores, ids = bank.addresses(tokens)
                row, col = bank.shared_query_proj(tokens).chunk(2, dim=-1)
                grid = (row @ bank.keys[:n].T).unsqueeze(2) + (col @ bank.keys[n:].T).unsqueeze(1)
                expected, indices = grid.flatten(1).topk(32)
                self.assertTrue(torch.equal(ids, indices))
                torch.testing.assert_close(scores, expected.softmax(-1))

    def test_split_exports_must_be_disjoint(self):
        with TemporaryDirectory() as tmp:
            shared = Path(tmp) / "shared.pth"
            extra = Path(tmp) / "extra.pth"
            torch.save({"shared": torch.arange(2)}, shared)
            torch.save({"extra": torch.arange(3)}, extra)
            self.assertEqual(set(read_state([shared, extra])), {"shared", "extra"})
            with self.assertRaisesRegex(ValueError, "Duplicate checkpoint key"):
                read_state([shared, shared])

    def test_nested_training_export_is_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "resume.pth"
            torch.save({"state": {"weight": torch.ones(1)}}, path)
            with self.assertRaisesRegex(ValueError, "inference state dictionary"):
                read_state([path])

    def test_mask_union_counts_overlaps_once(self):
        bank = MemoryBank(width=8)
        bank.protected_key_mask[1] = True
        bank.protected_key_mask[64 + 4] = True
        with self.assertRaisesRegex(ValueError, "Protected value mask"):
            bank.protection_counts()
        grid = bank.protected_value_mask.view(64, 64)
        grid[1, :] = True
        grid[:, 4] = True
        self.assertEqual(bank.protection_counts(), {
            "protected_rows": 1, "protected_columns": 1,
            "associated_values": 127, "unrestricted_values": 3969,
        })

    def test_fingerprint_includes_shape_and_content(self):
        x = torch.arange(4)
        baseline = tensor_fingerprint({"x": x})
        self.assertNotEqual(baseline, tensor_fingerprint({"x": x.view(2, 2)}))
        self.assertNotEqual(baseline, tensor_fingerprint({"x": x + 1}))


if __name__ == "__main__":
    unittest.main()
