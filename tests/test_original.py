"""The raw analytical state may include exactly two unused training matrices."""
from unittest import TestCase
from unittest.mock import patch

import torch

from s2lmem.checkpoints import MODELS, inference_tensors, load_model


class OriginalCheckpointTests(TestCase):
    def setUp(self):
        self.name = "pure_pin/obv2_inc10_ham_s1993"
        self.spec = MODELS[self.name]
        self.inference = {"weight": torch.ones(2, 3)}
        # Shapes match the original files without allocating the 2 GiB inverse.
        self.state = dict(self.inference)
        self.state["R"] = torch.empty(16384, 16384, device="meta", dtype=torch.float64)
        self.state["normal_fc.weight"] = torch.empty(1000, 16384, device="meta", dtype=torch.float32)

    def test_original_and_compact_use_the_same_inference_keys(self):
        compact = inference_tensors(self.state, self.spec)
        self.assertEqual(set(compact), {"weight"})
        self.assertIs(compact["weight"], self.inference["weight"])
        self.assertEqual(len(self.state), 3)
        self.assertIs(inference_tensors(compact, self.spec), compact)

    def test_rejects_incomplete_or_incompatible_training_tensors(self):
        for key in ("R", "normal_fc.weight"):
            with self.subTest(key=key):
                missing = self.state.copy()
                del missing[key]
                with self.assertRaisesRegex(ValueError, "training tensors"):
                    inference_tensors(missing, self.spec)
                wrong_shape = self.state.copy()
                wrong_shape[key] = self.state[key][1:]
                with self.assertRaisesRegex(ValueError, "training tensors"):
                    inference_tensors(wrong_shape, self.spec)
                wrong_type = self.state.copy()
                wrong_type[key] = self.state[key].to(dtype=torch.float16)
                with self.assertRaisesRegex(ValueError, "training tensors"):
                    inference_tensors(wrong_type, self.spec)

    def test_never_drops_unknown_or_care_weights(self):
        state = dict(self.state, unknown=torch.tensor(1))
        self.assertIn("unknown", inference_tensors(state, self.spec))
        self.assertIs(inference_tensors(state, {"architecture": "care"}), state)

    def test_training_keys_do_not_bypass_model_verification(self):
        with patch("s2lmem.checkpoints.read_state", return_value=self.state):
            with self.assertRaisesRegex(ValueError, "do not match"):
                load_model(self.name, ["example.pth"])
