"""Inference for archived CARE networks with task-conditional experts.

Adapted from the CaRE and PIN implementations for offline inference.
See THIRD_PARTY.md and LICENSES for the upstream projects and notices.
"""

from itertools import groupby

import torch
from timm.layers import PatchEmbed
from torch import nn
from torch.nn import functional as F

from .memory import MemoryBank


def task_sizes(spec):
    """The last class group can be smaller than the requested increment."""
    total, first, step = spec["classes"], spec["initial"], spec["increment"]
    if not (1 <= first <= total and step >= 1):
        raise ValueError("Invalid class schedule")
    sizes = [first] + [min(step, total - i) for i in range(first, total, step)]
    if len(sizes) != spec["tasks"]:
        raise ValueError("Task count disagrees with class schedule")
    return sizes


class Adapter(nn.Module):
    def __init__(self, bottleneck):
        super().__init__()
        self.adapter_layer_norm_before = nn.LayerNorm(768)
        self.down_proj = nn.Linear(768, bottleneck)
        self.up_proj = nn.Linear(bottleneck, 768)
        self.scale = nn.Parameter(torch.empty(768))

    def forward(self, x):
        x = self.adapter_layer_norm_before(x)
        return self.up_proj(F.relu(self.down_proj(x))) * self.scale


class ExpertMixture(nn.Module):
    """A shared adapter and one expert, router and auxiliary head per task."""

    def __init__(self, sizes):
        super().__init__()
        self.shared_adapter = Adapter(64)
        self.adapter = nn.ModuleList(Adapter(16) for _ in sizes)
        self.router = nn.ModuleList(nn.Linear(768, i + 1) for i in range(len(sizes)))
        self.latent_head = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(768), nn.Linear(768, size)) for size in sizes
        )

    @staticmethod
    def entropy(heads):
        # Consecutive heads with the same class count can share one softmax.
        result = []
        for _, group in groupby(heads, key=lambda t: t.shape[-1]):
            probs = torch.stack(list(group)).softmax(dim=-1)
            result.append(-(probs * (probs + 1e-10).log()).sum(dim=-1))
        return torch.cat(result)

    @classmethod
    def select(cls, scores, heads, count):
        """Choose the lowest-entropy routers separately for each image."""
        if count >= len(scores):
            return scores
        entropy = cls.entropy(heads)
        if count == 1:
            indices = entropy.argmin(dim=0, keepdim=True)
        else:
            indices = entropy.topk(count, dim=0, largest=False).indices
        return scores.gather(0, indices.unsqueeze(-1).expand(-1, -1, scores.size(-1)))

    @staticmethod
    def mix(scores, experts):
        # Keep up to three experts per selected router. Preserve the archived
        # order of floating-point operations when summing across routers.
        if scores.size(-1) > 3:
            indices = scores.topk(3, dim=-1).indices
            mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, indices, True)
            scores = scores.masked_fill(~mask, -100)
        weights = scores.softmax(dim=-1)
        if len(weights) == 1:
            return torch.einsum("be,benc->bnc", weights.sum(0), experts)
        expanded = experts.unsqueeze(1).expand(-1, len(weights), -1, -1, -1)
        return torch.einsum("rbe,brenc->bnc", weights, expanded)

    def forward(self, x, task):
        shared = self.shared_adapter(x)
        count = len(self.adapter) if task is None else task + 1
        if count == 1:
            return self.adapter[0](x) + shared

        outputs, heads, scores = [], [], []
        for i in range(count):
            output = self.adapter[i](x)
            cls = output[:, 0]
            outputs.append(output)
            heads.append(self.latent_head[i](cls))
            scores.append(F.pad(self.router[i](cls), (0, count - i - 1), value=-torch.inf))

        if task is None:
            routers = self.select(torch.stack(scores), heads, 2)
        else:
            previous = self.select(torch.stack(scores[:-1]), heads[:-1], 1)
            routers = torch.cat((previous, scores[-1].unsqueeze(0)))
        return self.mix(routers, torch.stack(outputs, dim=1)) + shared


class Attention(nn.Module):
    """Split Q, K and V projections match the stored parameter layout."""

    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(768, 768)
        self.k_proj = nn.Linear(768, 768)
        self.v_proj = nn.Linear(768, 768)
        self.proj = nn.Linear(768, 768)

    def forward(self, x):
        batch, length, width = x.shape

        def split(t):
            heads = t.view(batch, length, 12, 64).transpose(1, 2).contiguous()
            return heads.view(batch * 12, length, 64)

        q, k, v = split(self.q_proj(x)), split(self.k_proj(x)), split(self.v_proj(x))
        scores = torch.bmm(q, k.transpose(1, 2)) * (64 ** -0.5)
        out = torch.bmm(scores.softmax(-1), v)
        out = out.view(batch, 12, length, 64).transpose(1, 2)
        return self.proj(out.reshape(batch, length, width))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(768, eps=1e-6)
        self.attn = Attention()
        self.norm2 = nn.LayerNorm(768, eps=1e-6)
        self.fc1 = nn.Linear(768, 3072)
        self.fc2 = nn.Linear(3072, 768)
        # The archive contains this gate even when branches never overlap.
        self.fusion_gate = nn.Sequential(nn.Linear(768, 1), nn.Sigmoid())

    def forward(self, x, adapter, memory, scale, task):
        x = x + self.attn(self.norm1(x))
        y = self.fc2(F.gelu(self.fc1(self.norm2(x))))
        if adapter is not None:
            y = y + adapter(x, task)
        elif memory is not None:
            y = y + memory(x) * scale
        return x + y


class Backbone(nn.Module):
    def __init__(self, spec, sizes):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size=224, patch_size=16, in_chans=3, embed_dim=768)
        self.cls_token = nn.Parameter(torch.empty(1, 1, 768))
        self.pos_embed = nn.Parameter(torch.empty(1, 197, 768))
        self.blocks = nn.ModuleList(Block() for _ in range(12))
        self.norm = nn.LayerNorm(768, eps=1e-6)
        # Retain the original ViT head and wrapper scales for strict loading.
        self.head = nn.Linear(768, spec["classes"])
        self.scale = spec["scale"]
        self.shared_memory_pool = MemoryBank(n=spec["keys_per_axis"]) if spec["blocks"] else None
        self.shared_memory_wrappers = nn.ModuleDict()
        for i in spec["blocks"]:
            wrapper = nn.Module()
            wrapper.register_parameter("ctx_scale", nn.Parameter(torch.empty(1)))
            self.shared_memory_wrappers[str(i)] = wrapper

        self.adapter = nn.ModuleDict({
            f"adapter_layer{i}": ExpertMixture(sizes) for i in range(12)
            if i not in spec["blocks"] and i not in spec["disabled"]
        })

    def forward(self, images, task):
        patches = self.patch_embed(images)
        cls = self.cls_token.expand(len(images), -1, -1)
        x = torch.cat((cls, patches), dim=1) + self.pos_embed
        for i, block in enumerate(self.blocks):
            key = f"adapter_layer{i}"
            adapter = self.adapter[key] if key in self.adapter else None
            memory = self.shared_memory_pool if str(i) in self.shared_memory_wrappers else None
            x = block(x, adapter, memory, self.scale, task)
        return self.norm(x)[:, 0]


class CosineClassifier(nn.Module):
    def __init__(self, sizes):
        super().__init__()
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(768, size, bias=False)) for size in sizes
        )

    def forward(self, features):
        x = F.normalize(features.float(), dim=1)
        outputs = [F.linear(x, F.normalize(head[0].weight.float(), dim=1)) for head in self.heads]
        return torch.cat(outputs, dim=1)


class CareViT(nn.Module):
    """Task-agnostic prediction with optional iterative score refinement."""

    def __init__(self, spec):
        super().__init__()
        sizes = task_sizes(spec)
        self.iterative = spec["iterative"]
        self.backbone = Backbone(spec, sizes)
        self.fc = CosineClassifier(sizes)

    def forward(self, images):
        logits = self.fc(self.backbone(images, None))
        if not self.iterative:
            return logits

        # For each image, combine the task-agnostic prediction with the
        # lowest-entropy prediction over all possible task conditions.
        best = best_entropy = None
        finite = torch.isfinite(logits).all()
        for task in range(len(self.fc.heads)):
            scores = self.fc(self.backbone(images, task))
            probs = (scores * 20).softmax(dim=1)
            entropy = -(probs * (probs + 1e-10).log()).sum(dim=1)
            finite = finite & torch.isfinite(scores).all() & torch.isfinite(entropy).all()
            if best is None:
                best, best_entropy = probs, entropy
            else:
                update = entropy < best_entropy
                best = torch.where(update[:, None], probs, best)
                best_entropy = torch.where(update, entropy, best_entropy)
        if not finite:
            raise ValueError("Non-finite scores in iterative CARE prediction")
        return (logits * 20).softmax(dim=1) + best


def build(spec):
    with torch.device("meta"):
        return CareViT(spec)
