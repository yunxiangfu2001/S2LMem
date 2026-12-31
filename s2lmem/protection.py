"""Protected half-keys and their corresponding values in the archived SLC runs."""

import torch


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
