"""Small synthetic retrieval histories. The real per-task files remain private."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from s2lmem.protection import select_halfkeys
from s2lmem.records import from_counts, from_indices
from verify_protection import COUNTS, TRACES, verify


def digest(history):
    return hashlib.sha256(json.dumps(history, separators=(",", ":")).encode()).hexdigest()


class RetrievalTests(unittest.TestCase):
    def test_archive_coverage(self):
        self.assertEqual(set(COUNTS), {n for n in TRACES if not n.startswith("pure_pin/")})
        self.assertEqual(len(COUNTS), 15)
        for checksum in COUNTS.values():
            self.assertRegex(checksum, r"^[0-9a-f]{64}$")
        with self.assertRaises(ValueError):
            verify("", [], "log", records="directory")
        with self.assertRaises(ValueError):
            verify("", [])

    def test_joint_ranking(self):
        a = torch.tensor([2, 6, 3, 5])
        b = torch.tensor([3, 4, 8, 1])
        self.assertEqual(select_halfkeys(a, b), ([1], [2]))
        even = torch.full((4,), 4)
        self.assertEqual(select_halfkeys(a, even), ([1, 3], []))
        self.assertEqual(select_halfkeys(even, a), ([], [1, 3]))

    def test_rejects_ambiguous_or_invalid_counts(self):
        a = torch.tensor([6., 2., 1., 3.])
        for b in (
            torch.tensor([6., 5., 1., 0.]),
            torch.tensor([3., 3., 3., 3.]),
            torch.tensor([12., -1., 1., 0.]),
            torch.tensor([5., 1., 2.5, 3.5]),
            torch.tensor([5., 2., float("nan"), 0.]),
            a[:2], a.unsqueeze(0), None,
        ):
            with self.subTest(counts=b), self.assertRaises(ValueError):
                select_halfkeys(a, b)

    def test_histogram_identity_and_selected_keys(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "task0.pt"
            row, col = [8, 2, 5, 1], [3, 6, 3, 4]
            item = dict(task=0, axis="either", n_keys=4, topk=2,
                        row_counts=torch.Tensor(row), col_counts=torch.Tensor(col),
                        info={"current_rows": [0], "current_cols": [1]})
            torch.save(item, path)
            expected = digest([[0, row, col]])
            self.assertEqual(list(from_counts(tmp, 1, 4, expected)), [(0, 0, [0], [1], None)])
            with self.assertRaises(FileNotFoundError):
                list(from_counts(tmp, 2, 4, expected))
            with self.assertRaisesRegex(ValueError, "settings"):
                list(from_counts(tmp, 1, 8, expected))
            # A changed histogram may still lead to the very same winners.
            item["col_counts"] = torch.tensor([4., 6., 3., 3.])
            torch.save(item, path)
            with self.assertRaisesRegex(ValueError, "archived"):
                list(from_counts(tmp, 1, 4, expected))
            item["info"]["current_rows"] = [2]
            torch.save(item, path)
            with self.assertRaisesRegex(ValueError, "disagree"):
                list(from_counts(tmp, 1, 4, expected))

    def test_selection_files(self):
        with TemporaryDirectory() as tmp:
            item = dict(task=0, bank=0, rows=torch.tensor([3, 0]), cols=torch.empty(0, dtype=torch.long))
            torch.save(item, Path(tmp) / "selection_t0000.pt")
            expected = [(0, 0, [3, 0], [], None)]
            self.assertEqual(list(from_indices(tmp, 1, 1)), expected)
            for bank in range(2):
                path = Path(tmp) / f"selection_t0000_p{bank}.pt"
                torch.save(dict(item, bank=bank), path)
            self.assertEqual(list(from_indices(tmp, 1, 2)), expected + [(0, 1, [3, 0], [], None)])
            for change in ({"task": 1}, {"bank": 0}, {"cols": torch.empty(0)}):
                torch.save(dict(item, bank=1) | change, path)
                with self.assertRaises(ValueError):
                    list(from_indices(tmp, 1, 2))


if __name__ == "__main__":
    unittest.main()
