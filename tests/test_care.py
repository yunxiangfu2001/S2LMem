"""Check CARE routing, class schedules, preprocessing and score accounting."""

import unittest

import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from evaluate_cifar import evaluate, ordered_stream
from inference import image_transform
from s2lmem.care import ExpertMixture, task_sizes
from s2lmem.checkpoints import MODELS


class CareTests(unittest.TestCase):
    def test_checkpoint_layouts(self):
        for name, spec in MODELS.items():
            if spec["architecture"] != "care":
                continue
            with self.subTest(name=name):
                sizes = task_sizes(spec)
                self.assertEqual(sum(sizes), spec["classes"])
                self.assertEqual(len(sizes), spec["tasks"])
                self.assertEqual(spec["blocks"] + spec["disabled"], [3, 7, 11])
                self.assertEqual(bool(spec["blocks"]), bool(spec["keys_per_axis"]))

    def test_entropy_selection_per_image(self):
        # Opposite confident routers for the two images. Head widths differ.
        heads = [torch.tensor([[9.0, 0.0], [0.0, 0.0]]),
                 torch.tensor([[0.0, 0.0, 0.0], [9.0, 0.0, 0.0]])]
        logits = torch.arange(8).view(2, 2, 2)
        selected = ExpertMixture.select(logits, heads, 1)
        self.assertTrue(torch.equal(selected[0, 0], logits[0, 0]))
        self.assertTrue(torch.equal(selected[0, 1], logits[1, 1]))

    def test_router_sum(self):
        logits = torch.tensor([[[1., 3., 2., 0.]], [[2., -2., 3., 1.]]])
        experts = torch.arange(4.).view(1, 4, 1, 1)
        actual = ExpertMixture.mix(logits, experts)
        values, indices = logits.topk(3, dim=-1)
        expected = (values.softmax(-1) * indices).sum()
        torch.testing.assert_close(actual.squeeze(), expected)

    def test_transform_normalization(self):
        black = Image.new("RGB", (75, 54))
        for dataset, expected in [("imageneta", -1.), ("cifar224", -1.), ("imagenetr", 0.)]:
            spec = {"architecture": "care", "dataset": dataset}
            image = image_transform(spec)(black)
            self.assertEqual(image.shape, (3, 224, 224))
            self.assertTrue(torch.all(image == expected))

    def test_cifar_targets_and_class_order(self):
        class Data:
            classes = ["a", "b", "c"]
            targets = [1, 2, 0, 1, 0]

            def __len__(self):
                return len(self.targets)

        stream, remap = ordered_stream(Data(), ["c", "a", "b"])
        self.assertEqual(stream.indices, [1, 2, 4, 0, 3])
        self.assertEqual(remap.tolist(), [1, 2, 0])
        with self.assertRaises(ValueError):
            ordered_stream(Data(), ["a", "x", "b"])

    def test_final_accuracy_and_incomplete_batch(self):
        scores = torch.tensor([[6., 5., 4., 3., 2., 1.]]).repeat(3, 1)
        dataset = TensorDataset(scores, torch.tensor([1, 0, 5]))
        remap = torch.tensor([1, 0, 2, 3, 4, 5])
        loader = DataLoader(dataset, batch_size=2)
        metrics = evaluate(torch.nn.Identity(), loader, remap, "cpu")
        self.assertEqual(metrics, {"samples": 3, "correct": 1, "top1": 33.33, "top5": 66.67})
        with self.assertRaises(ValueError):
            evaluate(torch.nn.Identity(), DataLoader(dataset, batch_size=2, drop_last=True), remap, "cpu")


if __name__ == "__main__":
    unittest.main()
