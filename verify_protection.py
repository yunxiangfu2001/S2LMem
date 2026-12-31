"""Replay archived half-key selections and compare both masks with the saved model."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import torch

from s2lmem.checkpoints import MODELS, ROOT, load_model
from s2lmem.protection import update_protection

TRACES = json.loads((ROOT / "protection.json").read_text(encoding="utf-8"))
SHARED = re.compile(
    r"task(\d+) axis=either: current_rows=(\[[\d, ]*\]) current_cols=(\[[\d, ]*\]) "
    r"hist_rows=(\d+) hist_cols=(\d+) hist_values=(\d+) ema_values=(\d+) new_ema_values=(\d+)"
)
BANKED = re.compile(r"task (\d+) bank (\d+): rows=(\[[\d, ]*\]) cols=(\[[\d, ]*\])")


def selections(lines):
    """Read the two original log formats without executing any log content."""
    for number, line in enumerate(lines, 1):
        _, marker, event = line.partition("[halfkey-ema] ")
        if not marker or not event.startswith("task"):
            continue
        shared = SHARED.fullmatch(event.strip())
        banked = BANKED.fullmatch(event.strip())
        if shared:
            task, rows, cols, *counts = shared.groups()
            yield int(task), 0, json.loads(rows), json.loads(cols), list(map(int, counts))
        elif banked:
            task, bank, rows, cols = banked.groups()
            yield int(task), int(bank), json.loads(rows), json.loads(cols), None
        else:
            raise ValueError(f"Unrecognized half-key record on line {number}.")


def replay(lines, banks, tasks, expected_digest):
    """Check every task in order, including logged counts where available."""
    if not banks or tasks < 1:
        raise ValueError("Expected at least one active bank and task.")
    keys = [torch.zeros_like(b.protected_key_mask) for b in banks]
    values = [torch.zeros_like(b.protected_value_mask) for b in banks]
    last_growth = [0] * len(banks)
    trace = []
    for task, bank, rows, cols, counts in selections(lines):
        if (task, bank) != divmod(len(trace), len(banks)) or task >= tasks:
            raise ValueError("Missing, duplicated or out-of-order task or bank.")
        trace.append([task, bank, rows, cols])
        previous = int(values[bank].sum())
        keys[bank], values[bank] = update_protection(keys[bank], rows, cols)
        current = int(values[bank].sum())
        if current > previous:
            last_growth[bank] = task + 1
        if counts is not None:
            row, col = keys[bank].chunk(2)
            actual = [int(row.sum()), int(col.sum()), current, current, current - previous]
            if actual != counts:
                raise ValueError(f"Protection counts disagree after task {task + 1}.")

    if len(trace) != tasks * len(banks):
        raise ValueError("Incomplete selection history.")
    digest = hashlib.sha256(json.dumps(trace, separators=(",", ":")).encode()).hexdigest()
    if digest != expected_digest:
        raise ValueError("Selected half-keys do not match the archived run.")
    summary = []
    for i, bank in enumerate(banks):
        if not torch.equal(keys[i], bank.protected_key_mask) or not torch.equal(values[i], bank.protected_value_mask):
            raise ValueError(f"Replayed masks differ from checkpoint bank {i}.")
        summary.append({"bank": i, "last_value_growth_task": last_growth[i], **bank.protection_counts()})
    return {"updates": len(trace), "selection_sha256": digest, "banks": summary}


def verify(name, paths, log):
    spec = MODELS[name]
    model, _ = load_model(name, paths, "cpu")
    if spec.get("independent"):
        banks = list(model.backbone.shared_memory_pools)
    else:
        banks = [model.backbone.shared_memory_pool]
    with Path(log).open(encoding="utf-8-sig") as lines:
        result = replay(lines, banks, spec["tasks"], TRACES[name])
    return {"run": name, "tasks": spec["tasks"], **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, choices=sorted(TRACES))
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--log", type=Path, required=True, help="Local training log with half-key selections")
    args = parser.parse_args()
    if len(args.checkpoint) not in (1, 2):
        parser.error("Supply one checkpoint file or two disjoint parts.")
    try:
        result = verify(args.run, args.checkpoint, args.log)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
