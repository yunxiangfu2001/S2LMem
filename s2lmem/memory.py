# Copyright (c) Meta Platforms, Inc. and affiliates.
"""Product-key lookup adapted from PIN for the archived memory shapes."""

import torch
from torch import nn


class MemoryBank(nn.Module):
    """Retrieve the top 32 values from a factored table."""

    def __init__(self, width=768, n=64):
        super().__init__()
        self.n = n
        self.keys = nn.Parameter(torch.empty(2 * n, 384))
        self.values = nn.EmbeddingBag(n * n, 384, mode="sum")
        self.shared_query_proj = nn.Linear(width, 768)
        self.shared_value_proj_linear = nn.Linear(384, width)
        # The archived state includes consolidation masks even at inference.
        self.register_buffer("protected_key_mask", torch.zeros(2 * n, dtype=torch.bool))
        self.register_buffer("protected_value_mask", torch.zeros(n * n, dtype=torch.bool))

    def addresses(self, tokens):
        k, n = 32, self.n
        row, col = self.shared_query_proj(tokens).chunk(2, dim=-1)
        rscore, ri = (row @ self.keys[:n].T).topk(k)
        cscore, ci = (col @ self.keys[n:].T).topk(k)
        pairs = (rscore.unsqueeze(-1) + cscore.unsqueeze(-2)).flatten(-2)
        scores, best = pairs.topk(k)
        ids = ri.gather(-1, best // k) * n + ci.gather(-1, best % k)
        return scores.softmax(-1, dtype=torch.float32), ids

    def forward(self, x):
        scores, ids = self.addresses(x.flatten(0, 1))
        values = self.values(ids, per_sample_weights=scores)
        return self.shared_value_proj_linear(values).view_as(x)

    def protection_counts(self):
        """Check the saved masks and count the union of protected rows and columns."""
        rows, columns = self.protected_key_mask.chunk(2)
        expected = (rows[:, None] | columns[None, :]).flatten()
        if not torch.equal(expected, self.protected_value_mask):
            raise ValueError("Protected value mask disagrees with protected keys")
        associated = int(expected.sum())
        return {
            "protected_rows": int(rows.sum()),
            "protected_columns": int(columns.sum()),
            "associated_values": associated,
            "unrestricted_values": expected.numel() - associated,
        }
