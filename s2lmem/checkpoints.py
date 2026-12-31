"""Offline loading of archived models and inference exports."""

import hashlib
import json
from pathlib import Path

import torch

from . import analytical, care

ROOT = Path(__file__).resolve().parents[1] / "checkpoints"
MODELS = json.loads((ROOT / "models.json").read_text(encoding="utf-8"))


def tensor_fingerprint(tensors):
    """Hash tensor contents independently of the PyTorch serialization format."""
    info = {}
    for name, tensor in tensors.items():
        array = tensor.detach().cpu().contiguous().numpy()
        raw = memoryview(array).cast("B") if array.size else b""
        info[name] = [str(tensor.dtype), list(tensor.shape), hashlib.sha256(raw).hexdigest()]
    data = json.dumps(info, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def read_state(paths):
    state = {}
    for path in paths:
        if not Path(path).is_file():
            raise FileNotFoundError(f"Missing checkpoint file: {path}")
        part = torch.load(str(path), weights_only=True, mmap=True, map_location="cpu")
        if not isinstance(part, dict) or not part or not all(
            isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in part.items()
        ):
            raise ValueError(f"Expected an inference state dictionary in {path}")
        overlap = state.keys() & part.keys()
        if overlap:
            raise ValueError(f"Duplicate checkpoint key: {min(overlap)}")
        state.update(part)
    return state


def class_order(spec):
    path = ROOT / "labels" / f"{spec['dataset']}-s{spec['seed']}.json"
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != spec["class_order_sha256"]:
        raise ValueError(f"Class order digest mismatch for {path.name}")
    labels = json.loads(contents)
    if len(labels) != spec["classes"] or len(set(labels)) != len(labels):
        raise ValueError("Expected one distinct label per output class")
    return labels


def inference_tensors(state, spec):
    """Recognize the two training-only matrices in original analytical checkpoints."""
    extra = {"R", "normal_fc.weight"}
    if spec["architecture"] != "analytical" or not extra.intersection(state):
        return state
    width = 16384
    if (
        not extra.issubset(state)
        or state["R"].shape != (width, width)
        or state["R"].dtype != torch.float64
        or state["normal_fc.weight"].shape != (spec["classes"], width)
        or state["normal_fc.weight"].dtype != torch.float32
    ):
        raise ValueError("Unexpected analytical training tensors")
    # Neither the inverse covariance nor the training head participates in inference.
    # The caller still verifies every remaining tensor against the selected run.
    return {key: value for key, value in state.items() if key not in extra}


def load_model(name, paths, device="cpu"):
    """Load a flat checkpoint or the two disjoint parts of an inference export."""
    spec = MODELS[name]
    labels = class_order(spec)
    state = inference_tensors(read_state(paths), spec)
    if len(state) != spec["tensor_count"] or tensor_fingerprint(state) != spec["inference_sha256"]:
        raise ValueError(f"Checkpoint tensors do not match the selected run: {name}")
    if spec["architecture"] == "care":
        model = care.build(spec)
    elif spec["architecture"] == "analytical":
        model = analytical.build(spec, state)
    else:
        raise ValueError("Unknown architecture")
    model.load_state_dict(state, strict=True, assign=True)
    return model.requires_grad_(False).to(device).eval(), labels
