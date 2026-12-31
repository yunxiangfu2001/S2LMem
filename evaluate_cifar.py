"""Measure final top-1 and top-5 accuracy on the local CIFAR-100 test split."""

import argparse
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR100

from inference import image_transform
from s2lmem.checkpoints import MODELS, load_model

RUNS = sorted(name for name, spec in MODELS.items() if spec["dataset"] == "cifar224")


def ordered_stream(dataset, labels):
    """Reindex the original targets and group images in the saved class order."""
    if set(dataset.classes) != set(labels) or len(labels) != len(dataset.classes):
        raise ValueError("CIFAR-100 labels disagree with the saved class order")
    index = {label: i for i, label in enumerate(labels)}
    remap = torch.tensor([index[label] for label in dataset.classes])
    order = sorted(range(len(dataset)), key=lambda i: int(remap[dataset.targets[i]]))
    return Subset(dataset, order), remap


@torch.inference_mode()
def evaluate(model, loader, remap, device):
    hits1 = hits5 = total = 0
    for step, (images, raw_targets) in enumerate(loader, 1):
        scores = model(images.to(device))
        if scores.shape != (len(images), len(remap)) or not torch.isfinite(scores).all():
            raise ValueError("Unexpected output shape or non-finite scores")
        labels = remap[raw_targets]
        predictions = scores.topk(5, dim=1).indices.cpu()
        matches = predictions == labels[:, None]
        hits1 += int(matches[:, 0].sum())
        hits5 += int(matches.any(dim=1).sum())
        total += len(images)
        if step == 1 or step % 50 == 0 or step == len(loader):
            print(f"Evaluated {total}/{len(loader.dataset)} images", file=sys.stderr)
    if total == 0 or total != len(loader.dataset):
        raise ValueError("Incomplete test split")
    return {
        "samples": total,
        "correct": hits1,
        "top1": round(100 * hits1 / total, 2),
        "top5": round(100 * hits5 / total, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, choices=RUNS)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--data-root", type=Path, required=True, help="Parent of cifar-100-python/")
    parser.add_argument("--device", default="cpu", help="cpu or cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1 or len(args.checkpoint) not in (1, 2):
        parser.error("Use a positive batch size and one or two weight files.")

    spec = MODELS[args.run]
    try:
        dataset = CIFAR100(args.data_root, train=False, transform=image_transform(spec), download=False)
        if len(dataset) != 10000:
            raise ValueError("Expected all 10,000 CIFAR-100 test images")
        model, labels = load_model(args.run, args.checkpoint, args.device)
        stream, remap = ordered_stream(dataset, labels)
        loader = DataLoader(stream, batch_size=args.batch_size, shuffle=False)
        results = evaluate(model, loader, remap, args.device)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"run": args.run, "tasks": spec["tasks"], **results}, indent=2))


if __name__ == "__main__":
    main()
