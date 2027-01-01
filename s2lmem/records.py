"""Read private per-task records for the two protection formats in the archive."""

import hashlib
import json
from pathlib import Path

import torch

from .protection import select_halfkeys


def _load(path, task):
    record = torch.load(str(path), weights_only=True, map_location="cpu")
    if not isinstance(record, dict) or type(record.get("task")) is not int or record["task"] != task:
        raise ValueError(f"Wrong or missing task number in {path.name}.")
    return record


def from_counts(directory, tasks, width, expected_digest):
    """Recompute the two leading half-keys from each saved pair of histograms."""
    history = []
    for task in range(tasks):
        path = Path(directory) / f"task{task}.pt"
        item = _load(path, task)
        if (item.get("axis"), item.get("topk"), item.get("n_keys")) != ("either", 2, width):
            raise ValueError(f"Unexpected selection settings in {path.name}.")
        a, b = item.get("row_counts"), item.get("col_counts")
        rows, columns = select_halfkeys(a, b)
        if len(a) != width:
            raise ValueError(f"Wrong histogram width in {path.name}.")
        info = item.get("info")
        if not isinstance(info, dict) or (info.get("current_rows"), info.get("current_cols")) != (rows, columns):
            raise ValueError(f"Selected keys disagree with retrieval counts in {path.name}.")
        history.append([task, a.long().tolist(), b.long().tolist()])
        yield task, 0, rows, columns, None

    data = json.dumps(history, separators=(",", ":")).encode()
    if hashlib.sha256(data).hexdigest() != expected_digest:
        raise ValueError("Retrieval counts do not match the archived run.")


def from_indices(directory, tasks, bank_count):
    """The original pure models saved selected indices without their counts."""
    for task in range(tasks):
        for bank in range(bank_count):
            suffix = f"_p{bank}" if bank_count > 1 else ""
            path = Path(directory) / f"selection_t{task:04d}{suffix}.pt"
            item = _load(path, task)
            if type(item.get("bank")) is not int or item["bank"] != bank:
                raise ValueError(f"Wrong or missing bank in {path.name}.")
            for key in ("rows", "cols"):
                ids = item.get(key)
                if not isinstance(ids, torch.Tensor) or ids.dtype != torch.int64 or ids.ndim != 1:
                    raise ValueError(f"Invalid {key} in {path.name}.")
            yield task, bank, item["rows"].tolist(), item["cols"].tolist(), None
