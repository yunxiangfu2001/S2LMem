"""Evaluate the final top-1 accuracy of an archived checkpoint on its ImageFolder test split."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

from inference import image_transform
from s2lmem.checkpoints import MODELS, load_model

# Each digest covers the sorted class names, image counts and relative filenames.
# The archive did not record hashes of the image pixels.
SPLITS = {
    "imageneta": (1519, "e1b6af7c70644dc472a6fd0fe2dd7d4177f4a9671ad38840e504adb65d80b0f7"),
    "imagenetr": (6000, "e8aca4dc571beb29a627ae23f8031f0759b79eb3a395f2cbf1fa12eaa14465ea"),
    "objectnet": (6628, "fa03f7c38acd565f6e7b0644dce85fdc819745052d8cbdf2178165ff1f5a5b69"),
    "omnibenchmark": (5985, "9521c435af9944e9ea759668e77b294aacea36eca980c3a90cf462131aacb3e6"),
    "omnibenchmarkv2": (19849, "3553dc3f63e6f512790a4fddcca1bd8022437d01dc231149020be2c50381926d"),
}
RUNS = sorted(name for name, spec in MODELS.items() if spec["dataset"] in SPLITS)


def _digest(items):
    return hashlib.sha256(json.dumps(items, separators=(",", ":")).encode("utf-8")).hexdigest()


def split_signature(dataset):
    """Hash the split layout independently of its location and filesystem enumeration order."""
    groups = {name: [] for name in dataset.classes}
    for path, index in dataset.samples:
        name = dataset.classes[index]
        relative = Path(path).relative_to(Path(dataset.root) / name)
        groups[name].append(relative.as_posix())
    rows = [(name, len(files), _digest(sorted(files))) for name, files in sorted(groups.items())]
    return len(dataset), _digest(rows)


def ordered_test(dataset, labels, signature):
    """Group by the saved class order while retaining each class's original sample order."""
    if len(labels) != len(dataset.classes) or set(labels) != set(dataset.classes):
        raise ValueError("Test class folders disagree with the checkpoint class order.")
    if split_signature(dataset) != signature:
        raise ValueError("Image counts or filenames differ from the archived test split.")
    index = {label: i for i, label in enumerate(labels)}
    remap = [index[name] for name in dataset.classes]
    indices = sorted(range(len(dataset)), key=lambda i: remap[dataset.targets[i]])
    return Subset(dataset, indices), torch.tensor(remap)


@torch.inference_mode()
def evaluate(model, loader, remap, spec, device):
    analytical = spec["architecture"] == "analytical"
    hits = total = 0
    for step, (images, targets) in enumerate(loader, 1):
        scores = model(images.to(device))
        if scores.shape != (len(images), len(remap)) or not torch.isfinite(scores).all():
            raise ValueError("Unexpected output shape or non-finite scores.")
        # Preserve the reference classifiers' handling of ties.
        if analytical:
            predicted = scores.argmax(dim=1)
        else:
            predicted = scores.topk(min(5, spec["initial"]), dim=1).indices[:, 0]
        hits += int((predicted.cpu() == remap[targets]).sum())
        total += len(images)
        if step == 1 or step % 100 == 0 or step == len(loader):
            print(f"Evaluated {total}/{len(loader.dataset)} images", file=sys.stderr)
    if not total or total != len(loader.dataset):
        raise ValueError("Incomplete test split.")
    # Analytical logs rounded the fraction before converting to percent.
    pct = np.round(hits / total, 4) * 100 if analytical else np.round(100 * hits / total, 2)
    return {"samples": total, "correct": hits, "top1": round(float(pct), 2)}


def evaluate_run(name, paths, test_root, device, batch_size, workers):
    spec = MODELS[name]
    dataset = ImageFolder(test_root, transform=image_transform(spec))
    model, labels = load_model(name, paths, device)
    stream, remap = ordered_test(dataset, labels, SPLITS[spec["dataset"]])
    loader = DataLoader(stream, batch_size=batch_size, shuffle=False, num_workers=workers)
    metrics = evaluate(model, loader, remap, spec, device)
    return {"run": name, "tasks": spec["tasks"], **metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, choices=RUNS)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--test-root", type=Path, required=True, help="Test folder containing one directory per class")
    parser.add_argument("--device", default="cpu", help="cpu or cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0 or len(args.checkpoint) not in (1, 2):
        parser.error("Use a positive batch size, a nonnegative worker count and one or two checkpoint files.")
    try:
        result = evaluate_run(args.run, args.checkpoint, args.test_root, args.device, args.batch_size, args.workers)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
