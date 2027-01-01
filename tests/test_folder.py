"""Test split integrity, ordering and final accuracy independently of weights or real data."""

from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import ImageFolder

from evaluate_folder import evaluate, ordered_test, split_signature


class TestFolder(unittest.TestCase):
    def test_class_mapping_and_split_integrity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("a/1.png", "a/sub/2.png", "b/3.png"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (4, 4)).save(path)
            images = ImageFolder(root)
            signature = split_signature(images)
            stream, remap = ordered_test(images, ["b", "a"], signature)
            self.assertEqual(stream.indices, [2, 0, 1])
            self.assertEqual(remap.tolist(), [1, 0])
            with self.assertRaisesRegex(ValueError, "class folders"):
                ordered_test(images, ["a", "a"], signature)
            (root / "a/sub/2.png").rename(root / "a/sub/4.png")
            with self.assertRaisesRegex(ValueError, "filenames"):
                ordered_test(ImageFolder(root), ["b", "a"], signature)
            (root / "a/sub/4.png").unlink()
            with self.assertRaisesRegex(ValueError, "counts"):
                ordered_test(ImageFolder(root), ["b", "a"], signature)

    def test_aggregation_and_remapping(self):
        logits = torch.tensor([[2., 1., 0.], [1., 0., 2.], [0., 2., 1.]])
        stream = TensorDataset(logits, torch.tensor([2, 1, 2]))
        loader = DataLoader(stream, batch_size=2)
        for family in ("care", "analytical"):
            spec = {"architecture": family, "initial": 2}
            result = evaluate(torch.nn.Identity(), loader, torch.tensor([1, 2, 0]), spec, "cpu")
            self.assertEqual(result, {"samples": 3, "correct": 2, "top1": 66.67})

    def test_invalid_inference(self):
        scores = torch.ones(3, 2)
        spec = {"architecture": "analytical"}
        dataset = TensorDataset(scores, torch.arange(3) % 2)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            evaluate(torch.nn.Identity(), DataLoader(dataset, batch_size=2, drop_last=True), torch.arange(2), spec, "cpu")
        with self.assertRaisesRegex(ValueError, "shape"):
            evaluate(torch.nn.Identity(), DataLoader(dataset), torch.arange(3), spec, "cpu")
        scores[-1, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            evaluate(torch.nn.Identity(), DataLoader(dataset), torch.arange(2), spec, "cpu")


if __name__ == "__main__":
    unittest.main()
