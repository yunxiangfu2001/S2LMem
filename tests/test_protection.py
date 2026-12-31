"""Small examples of the archived protection rules. No weights or logs required."""

import hashlib
import json
import unittest

import torch

from s2lmem.checkpoints import MODELS
from s2lmem.memory import MemoryBank
from s2lmem.protection import update_protection
from verify_protection import TRACES, replay, selections


def digest(trace):
    return hashlib.sha256(json.dumps(trace, separators=(",", ":")).encode()).hexdigest()


def bank_with_masks(rows, cols):
    bank = MemoryBank(n=4)
    bank.protected_key_mask[rows] = True
    bank.protected_key_mask[[4 + c for c in cols]] = True
    for i in range(16):
        bank.protected_value_mask[i] = i // 4 in rows or i % 4 in cols
    return bank


class ProtectionTests(unittest.TestCase):
    def test_archived_traces(self):
        self.assertEqual(len(TRACES), 19)
        for name, checksum in TRACES.items():
            self.assertTrue(MODELS[name]["blocks"])
            self.assertRegex(checksum, r"^[0-9a-f]{64}$")

    def test_union_and_repeated_selections(self):
        start = torch.zeros(8, dtype=torch.bool)
        keys, values = update_protection(start, [1], [1])
        self.assertFalse(start.any())
        self.assertEqual(values.nonzero().flatten().tolist(), [1, 4, 5, 6, 7, 9, 13])
        updated, kept = update_protection(keys, [1, 2], [])
        self.assertEqual(int(keys.sum()), 2)
        self.assertEqual(int(updated.sum()), 3)
        self.assertEqual(int(kept.sum()), 10)
        self.assertTrue(torch.equal(kept, update_protection(updated, [1], [1])[1]))

    def test_bad_shape_and_key_ids(self):
        for wrong in (torch.zeros(4), torch.zeros(3, dtype=torch.bool), torch.zeros(2, 2, dtype=torch.bool)):
            with self.assertRaises(ValueError):
                update_protection(wrong, [0], [1])
        for rows, cols in (([], [1]), ([0, 0], []), ([0], [-1]), ([4], [1]), ([], [False, 0])):
            with self.assertRaises(ValueError):
                update_protection(torch.zeros(8, dtype=torch.bool), rows, cols)

    def test_shared_bank(self):
        lines = [
            "prefix [halfkey-ema] snapshot keys=(8, 384)",
            "[halfkey-ema] task0 axis=either: current_rows=[1] current_cols=[1] "
            "hist_rows=1 hist_cols=1 hist_values=7 ema_values=7 new_ema_values=7",
            "[halfkey-ema] task1 axis=either: current_rows=[1] current_cols=[1] "
            "hist_rows=1 hist_cols=1 hist_values=7 ema_values=7 new_ema_values=0",
        ]
        banks = [bank_with_masks([1], [1])]
        checksum = digest([[0, 0, [1], [1]], [1, 0, [1], [1]]])
        result = replay(lines, banks, 2, checksum)
        self.assertEqual(result["banks"][0]["last_value_growth_task"], 1)
        self.assertEqual(result["updates"], 2)
        with self.assertRaisesRegex(ValueError, "counts"):
            replay(lines[:-1] + [lines[-1].replace("hist_rows=1", "hist_rows=2")], banks, 2, checksum)
        with self.assertRaisesRegex(ValueError, "archived"):
            replay(lines, banks, 2, "0" * 64)

    def test_independent_banks_and_mask_identity(self):
        lines = [
            "[halfkey-ema] task 0 bank 0: rows=[1, 0] cols=[]",
            "[halfkey-ema] task 0 bank 1: rows=[] cols=[2, 3]",
        ]
        banks = [bank_with_masks([1, 0], []), bank_with_masks([], [2, 3])]
        checksum = digest([[0, 0, [1, 0], []], [0, 1, [], [2, 3]]])
        result = replay(lines, banks, 1, checksum)
        self.assertEqual([b["protected_rows"] for b in result["banks"]], [2, 0])
        for invalid in (lines[:1], lines[::-1], lines + lines, [lines[0]] * 2):
            with self.assertRaises(ValueError):
                replay(invalid, banks, 1, checksum)
        with self.assertRaisesRegex(ValueError, "masks differ"):
            replay(lines, [bank_with_masks([0, 2], []), banks[1]], 1, checksum)
        banks[1].protected_value_mask[1] = True
        with self.assertRaisesRegex(ValueError, "masks differ"):
            replay(lines, banks, 1, checksum)

    def test_invalid_log_record(self):
        with self.assertRaisesRegex(ValueError, "line 2"):
            list(selections(["irrelevant", "[halfkey-ema] task 0 bank 0: rows=[bad] cols=[1]"]))


if __name__ == "__main__":
    unittest.main()
