"""Protected half-keys and their corresponding values in the archived SLC runs."""

import torch


def select_halfkeys(row_counts, column_counts):
    """Pick the two most frequently retrieved half-keys across both axes.

    Both choices can belong to the same axis. The archived runs have unique
    first and second ranks, so an ambiguous ordering indicates different data.
    """
    for counts in (row_counts, column_counts):
        if not isinstance(counts, torch.Tensor) or counts.ndim != 1 or len(counts) < 2:
            raise ValueError("Expected a vector of retrieval counts for each axis.")
        if counts.dtype not in (torch.float32, torch.int64):
            raise ValueError("Expected float32 or int64 retrieval counts.")
        if not torch.isfinite(counts).all() or (counts < 0).any() or (counts != counts.long()).any():
            raise ValueError("Expected finite nonnegative integer counts.")
    if len(row_counts) != len(column_counts):
        raise ValueError("Expected equal numbers of row and column keys.")

    n = len(row_counts)
    scores = torch.cat([row_counts.long(), column_counts.long()])
    values, indices = scores.topk(3)
    if values[0] == values[1] or values[1] == values[2]:
        raise ValueError("Expected two unambiguous leading half-keys.")
    chosen = indices[:2].tolist()
    return [i for i in chosen if i < n], [i - n for i in chosen if i >= n]


def update_protection(key_mask, rows, columns):
    """Add the two selected half-keys to a bank's protected set.

    The first half of key_mask indexes rows, the second half indexes columns.
    A value stays protected if either of its half-keys is protected. Return new
    masks so the caller can keep the previous state for comparison.
    """
    if key_mask.dtype != torch.bool or key_mask.ndim != 1 or not len(key_mask) or len(key_mask) % 2:
        raise ValueError("Expected a boolean vector with equally many row and column keys.")
    width = len(key_mask) // 2
    if len(rows) + len(columns) != 2:
        raise ValueError("These checkpoints select two half-keys per bank and task.")
    updated = key_mask.clone()
    for offset, selected in ((0, rows), (width, columns)):
        if any(type(i) is not int or i < 0 or i >= width for i in selected):
            raise ValueError("Half-key index outside the bank.")
        if len(set(selected)) != len(selected):
            raise ValueError("Repeated half-key on the same axis within one task.")
        for index in selected:
            updated[offset + index] = True
    row_mask, column_mask = updated.chunk(2)
    values = row_mask[:, None] | column_mask[None, :]
    return updated, values.flatten()
