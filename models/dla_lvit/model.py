"""Dual-Level Attention Lightweight Vision Transformer (DLA-LViT).

PROVENANCE STATEMENT
--------------------
"Dual-Level Attention Lightweight Vision Transformer" is not the name of one
uniquely specified published architecture, so this file DEFINES the architecture
being implemented, precisely and in code. It is a proposed design assembled from
two documented attention mechanisms; no paper is claimed as reproduced.

DUAL-LEVEL ATTENTION (the exact mechanism)
------------------------------------------
Level 1 - SPATIAL level (token attention with spatial-reduction keys/values)
    Global self-attention over the H*W token grid, but keys and values are
    computed from a stride-``sr_ratio`` spatial reduction of the token map. Cost
    drops from O(N^2) to O(N * N/r^2) per head, where N = HW/r^2 is the token
    count at that stage. With r=7 at stage 1 on a 224x224 patch, the reduced
    sequence has (224/4/7)^2 = 64 keys versus 3136 tokens, a ~49x reduction of
    the attention matrix area, which is what makes the model "lightweight".
    Convolutions are NOT used to replace attention here; long-range spatial
    mixing is preserved, just with a cheaper key/value set.

Level 2 - FEATURE/CHANNEL level (squeeze-excitation channel attention)
    Per-token channel recalibration: a global descriptor per channel is formed
    from BOTH average and max pooling over tokens, passed through a bottleneck
    MLP, and used to rescale every channel. This re-weights what the network
    attends to (which feature channels matter for this patch), complementing
    where it attends (level 1).

Each block is:  x + SpatialAttn(LN(x));  x + ChannelAttn(LN(x));  x + MLP(LN(x))
Between stages, 2x2 patch merging with LayerNorm halves the resolution and
doubles the width, giving a 4-stage pyramid (like a CNN) for efficient
multi-scale handling of 30 m satellite texture.

TASK TYPE: patch-level IMAGE CLASSIFICATION (one label per 224x224 window), the
same protocol as Swin/MTS/Prithvi in this project.

TEMPORAL INPUT: accepts ``(B,T,C,H,W)`` and uses frame 0, matching the
single-temporal baselines. Multi-temporal attention is out of scope here; that is
what MTS is for.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Level 1: spatial attention with spatial-reduced keys / values
# ---------------------------------------------------------------------------
class SpatialReductionAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, sr_ratio: int = 1,
                 attn_drop: float = 0.0, proj_drop: float = 0.0) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.sr_ratio = sr_ratio
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.sr_norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, H: int, W: int):
        B, N, C = x.shape
        q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        if self.sr_ratio > 1:
            x_ = x.transpose(1, 2).reshape(B, C, H, W)
            x_ = self.sr_norm(self.sr(x_).flatten(2).transpose(1, 2))
        else:
            x_ = x
        kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(out)), attn


# ---------------------------------------------------------------------------
# Level 2: feature / channel attention
# ---------------------------------------------------------------------------
class ChannelAttention(nn.Module):
    def __init__(self, dim: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(4, dim // reduction)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor):
        # dual pooling (avg + max) over the token axis, as in CBAM
        desc = x.mean(dim=1) + x.amax(dim=1)
        w = torch.sigmoid(self.fc2(F.gelu(self.fc1(desc))))
        return x * w.unsqueeze(1), w


class MLP(nn.Module):
    def __init__(self, dim: int, ratio: float = 2.0, drop: float = 0.0) -> None:
        super().__init__()
        hidden = int(dim * ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.dw = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, N, _ = x.shape
        h = self.fc1(x).transpose(1, 2).reshape(B, -1, H, W)
        h = self.act(self.dw(h)) + h                       # cheap local mixing
        h = h.flatten(2).transpose(1, 2)
        return self.drop(self.fc2(h))


class DualAttentionBlock(nn.Module):
    """Both attention levels in one block."""

    def __init__(self, dim: int, num_heads: int, sr_ratio: int,
                 mlp_ratio: float = 2.0, drop: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.spatial = SpatialReductionAttention(dim, num_heads, sr_ratio, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        self.channel = ChannelAttention(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio, drop)

    def forward(self, x: torch.Tensor, H: int, W: int):
        s, attn = self.spatial(self.norm1(x), H, W)
        x = x + s
        c, w = self.channel(self.norm2(x))
        x = x + c
        x = x + self.mlp(self.norm3(x), H, W)
        return x, attn, w


class PatchMerging(nn.Module):
    """2x2 non-overlapping merge: (H,W) -> (H/2,W/2), ``dim`` -> ``out_dim``.

    ``out_dim`` is explicit (usually 2x ``dim``, but the last stage may use a
    non-power-of-two width such as 384).
    """

    def __init__(self, dim: int, out_dim: Optional[int] = None) -> None:
        super().__init__()
        self.out_dim = int(out_dim or 2 * dim)
        self.norm = nn.LayerNorm(4 * dim)
        self.proj = nn.Linear(4 * dim, self.out_dim, bias=False)

    def forward(self, x: torch.Tensor, H: int, W: int):
        B, N, C = x.shape
        assert N == H * W, f"token count {N} != {H}x{W}"
        x = x.reshape(B, H, W, C)
        if H % 2 or W % 2:                      # pad if odd
            x = F.pad(x, (0, 0, 0, W % 2, 0, H % 2))
            H, W = x.shape[1], x.shape[2]
        x0 = x[:, 0::2, 0::2]
        x1 = x[:, 1::2, 0::2]
        x2 = x[:, 0::2, 1::2]
        x3 = x[:, 1::2, 1::2]
        x = torch.cat([x0, x1, x2, x3], dim=-1)
        x = self.norm(x.reshape(B, -1, 4 * C))
        return self.proj(x), H // 2, W // 2


class DualLevelAttentionLViT(nn.Module):
    def __init__(
        self,
        num_classes: int = 4,
        in_chans: int = 10,
        img_size: int = 224,
        dims: Tuple[int, ...] = (64, 128, 256, 384),
        depths: Tuple[int, ...] = (2, 2, 4, 2),
        heads: Tuple[int, ...] = (1, 2, 4, 8),
        sr_ratios: Tuple[int, ...] = (7, 4, 2, 1),
        stem_stride: int = 4,
        dropout: float = 0.1,
        band_names: Optional[List[str]] = None,
    ) -> None:
        super().__init__()
        assert len(dims) == len(depths) == len(heads) == len(sr_ratios) == 4
        assert img_size % (stem_stride * 8) == 0, (
            f"patch_size {img_size} must be divisible by {stem_stride * 8}"
        )
        self.num_classes = num_classes
        self.in_chans = in_chans
        self.img_size = img_size

        # ---- lightweight convolutional stem: /stem_stride, 2 conv layers ----
        mid = max(16, dims[0] // 2)
        self.stem = nn.Sequential(
            nn.Conv2d(in_chans, mid, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(mid), nn.GELU(),
            nn.Conv2d(mid, dims[0], 3, stride=stem_stride // 2, padding=1, bias=False),
            nn.BatchNorm2d(dims[0]),
        )
        self.stem_norm = nn.LayerNorm(dims[0])

        self.stages = nn.ModuleList()
        self.merges = nn.ModuleList()
        for i in range(4):
            self.stages.append(nn.ModuleList([
                DualAttentionBlock(dims[i], heads[i], sr_ratios[i], 2.0, dropout)
                for _ in range(depths[i])
            ]))
            if i < 3:
                self.merges.append(PatchMerging(dims[i], dims[i + 1]))
        self.norm = nn.LayerNorm(dims[-1])
        self.head = nn.Sequential(nn.Dropout(dropout),
                                  nn.Linear(dims[-1], num_classes))

        self.input_spec: Dict[str, object] = {
            "task": "patch-level classification",
            "temporal": "single (first frame)",
            "dual_attention": {
                "level_1_spatial": "global MHSA on tokens with stride-sr_ratio "
                                   "spatial reduction of keys/values",
                "level_2_channel": "squeeze-excitation channel attention "
                                   "(avg+max pooled descriptor, bottleneck MLP, sigmoid)",
                "sr_ratios": list(sr_ratios),
                "heads": list(heads),
                "dims": list(dims),
                "depths": list(depths),
            },
            "in_chans": in_chans,
            "patch_size": img_size,
            "band_names": band_names,
            "pretrained": "none (trained from scratch)",
        }

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        H, W = x.shape[-2], x.shape[-1]
        x = x.flatten(2).transpose(1, 2)
        x = self.stem_norm(x)
        for i, stage in enumerate(self.stages):
            for blk in stage:
                x, _, _ = blk(x, H, W)
            if i < len(self.merges):
                x, H, W = self.merges[i](x, H, W)
        x = self.norm(x)
        return x.mean(dim=1)

    def forward(self, image: torch.Tensor, temporal_mask: Optional[torch.Tensor] = None):
        x = image[:, 0] if image.dim() == 5 else image
        return self.head(self.forward_features(x))


def build_model(cfg, num_classes: int, in_chans: int, **kwargs) -> DualLevelAttentionLViT:
    return DualLevelAttentionLViT(
        num_classes=num_classes, in_chans=in_chans, img_size=cfg.patch_size,
        band_names=kwargs.get("band_names"),
        dims=tuple(kwargs.get("dims", (64, 128, 256, 384))),
        depths=tuple(kwargs.get("depths", (2, 2, 4, 2))),
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
