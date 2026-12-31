"""ViT-B/16 with product-key memory and a frozen analytical classifier.

Adapted from the PIN and MiN implementations. The product-key memory
implementation carries the notice Copyright (c) Meta Platforms, Inc. and
affiliates. See THIRD_PARTY.md and LICENSES for the original notices.
"""

import timm
import torch
from torch import nn
from torch.nn import functional as F


class MemoryBank(nn.Module):
    """Retrieve the top 32 values from a factored 64 x 64 table."""

    def __init__(self, width=768):
        super().__init__()
        self.keys = nn.Parameter(torch.empty(128, 384))
        self.values = nn.EmbeddingBag(4096, 384, mode="sum")
        self.shared_query_proj = nn.Linear(width, 768)
        self.shared_value_proj_linear = nn.Linear(384, width)
        # The archived state includes consolidation masks even at inference.
        self.register_buffer("protected_key_mask", torch.zeros(128, dtype=torch.bool))
        self.register_buffer("protected_value_mask", torch.zeros(4096, dtype=torch.bool))

    def addresses(self, tokens):
        k, n = 32, 64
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


class LayerScale(nn.Module):
    def __init__(self, learned):
        super().__init__()
        self.ctx_scale = nn.Parameter(torch.zeros(1))
        if learned:
            self.mem_scale = nn.Parameter(torch.zeros(1))


class AnalyticalViT(nn.Module):
    """Restore the exact module names and precision of the saved networks."""

    def __init__(self, spec, *, alias):
        super().__init__()
        vit = timm.create_model("vit_base_patch16_224.augreg_in21k", pretrained=False, num_classes=0)
        self.backbone = vit
        self.independent = spec["independent"]
        self.query_output = spec["query"] == "output"
        self.scale = spec["scale"]
        self.positions = {block: i for i, block in enumerate(spec["blocks"])}
        # Independent-bank checkpoints also contain an unused shared pool.
        vit.shared_memory_pool = MemoryBank()
        if self.independent:
            vit.shared_memory_pools = nn.ModuleList(MemoryBank() for _ in self.positions)
        elif alias:
            # Some shared-bank exports register the same parameters twice.
            vit.shared_memory_pools = nn.ModuleList([vit.shared_memory_pool])
        vit.shared_memory_wrappers = nn.ModuleDict(
            {str(i): LayerScale(self.query_output) for i in self.positions}
        )
        self.buffer = nn.Module()
        self.buffer.register_buffer("weight", torch.empty(768, 16384, dtype=torch.float64))
        self.register_buffer("weight", torch.empty(16384, spec["classes"], dtype=torch.float64))

    def forward(self, images):
        vit = self.backbone
        x = vit._pos_embed(vit.patch_embed(images))
        x = vit.norm_pre(vit.patch_drop(x))
        for i, block in enumerate(vit.blocks):
            incoming = x
            x = block(x)
            if i not in self.positions:
                continue
            bank = vit.shared_memory_pools[self.positions[i]] if self.independent else vit.shared_memory_pool
            if self.query_output:
                x = x + bank(x) * vit.shared_memory_wrappers[str(i)].mem_scale
            else:
                x = x + bank(incoming) * self.scale
        features = vit.forward_head(vit.norm(x), pre_logits=True)
        projected = F.relu(features.to(self.buffer.weight) @ self.buffer.weight)
        return projected @ self.weight


def build(spec, state):
    prefix = "backbone.shared_memory_pools.0."
    alias = not spec["independent"] and any(key.startswith(prefix) for key in state)
    if alias:
        for key in state:
            if key.startswith(prefix):
                other = "backbone.shared_memory_pool." + key[len(prefix):]
                if other not in state or not torch.equal(state[key], state[other]):
                    raise ValueError(f"Conflicting shared memory tensors for {key}")
    with torch.device("meta"):
        model = AnalyticalViT(spec, alias=alias)
    return model
