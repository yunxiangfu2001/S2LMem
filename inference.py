"""Run an offline checkpoint check or rank classes for one RGB image."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from s2lmem.checkpoints import MODELS, load_model


def image_transform(spec):
    """The archived CARE and analytical evaluators use different input pipelines."""
    bicubic = InterpolationMode.BICUBIC
    analytical = spec["architecture"] == "analytical"
    steps = []
    if analytical:
        steps.append(transforms.Resize((224, 224), interpolation=bicubic))
    steps.extend([
        transforms.Resize(256, interpolation=bicubic),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])
    if analytical or spec["dataset"] in {"imageneta", "cifar224"}:
        steps.append(transforms.Normalize((0.5,) * 3, (0.5,) * 3))
    return transforms.Compose(steps)


@torch.inference_mode()
def predict(name, paths, image=None, device="cpu"):
    model, labels = load_model(name, paths, device)
    if image is None:
        batch = torch.zeros(1, 3, 224, 224)
    else:
        with Image.open(image) as source:
            batch = image_transform(MODELS[name])(source.convert("RGB")).unsqueeze(0)
    scores = model(batch.to(device))
    if scores.shape != (1, len(labels)) or not torch.isfinite(scores).all():
        raise ValueError("Unexpected output shape or non-finite scores")
    result = {"run": name, "tasks": MODELS[name]["tasks"], "classes": len(labels)}
    if image is None:
        result["check"] = "verified tensors, strict load and finite forward pass"
        backbone = model.backbone
        spec = MODELS[name]
        if spec.get("independent"):
            banks = backbone.shared_memory_pools
        elif spec["blocks"]:
            banks = [backbone.shared_memory_pool]
        else:
            banks = []
        result["memory_banks"] = [bank.protection_counts() for bank in banks]
    else:
        values, indices = scores[0].topk(5)
        result["predictions"] = [
            {"index": i, "label": labels[i], "score": v}
            for i, v in zip(indices.tolist(), values.tolist())
        ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=sorted(MODELS), required=True)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True, help="One flat checkpoint or both parts of an inference export")
    parser.add_argument("--device", default="cpu", help="cpu or cuda:0")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Check with a synthetic input")
    mode.add_argument("--image", type=Path, help="Classify a local image")
    args = parser.parse_args()
    if len(args.checkpoint) not in (1, 2):
        parser.error("Supply one flat checkpoint or two disjoint parts.")
    try:
        print(json.dumps(predict(args.run, args.checkpoint, args.image, args.device), indent=2))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
