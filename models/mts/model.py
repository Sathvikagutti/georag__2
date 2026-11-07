"""Multi-Temporal Swin Transformer (MTS) - a CUSTOM architecture.

PROVENANCE STATEMENT
--------------------
This is a custom, explicitly specified architecture. It is NOT claimed to
reproduce any specific published paper, and no citation is asserted. It reuses
two well-established published mechanisms as building blocks:

  * a Swin Transformer image encoder (Liu et al., 2021, "Swin Transformer:
    Hierarchical Vision Transformer using Shifted Windows") - via ``timm``;
  * a standard Transformer encoder layer for temporal fusion (Vaswani et al.,
    2017).

Everything that combines them (the delta branch, the temporal-type embedding,
the masked dual pooling) is defined here, in code, and is described below.

ARCHITECTURE (exact)
--------------------
1. SHARED SPATIAL ENCODER
   One Swin backbone, shared weights across timesteps (parameter count therefore
   does not grow with T). For frame t it yields a pooled embedding
       f_t = Swin(x_t) in R^D,   D = 768 for swin_tiny.

2. TEMPORAL DELTA BRANCH  (the documented fusion mechanism)
       d_t = f_t - f_{t-1},  d_0 = 0
   ``d_t`` is a first-order temporal difference embedding: it encodes *what
   changed* between consecutive observations, which is exactly the signal LULC
   change detection needs. A delta token is only valid when both frames t and
   t-1 exist; otherwise it is masked out.

3. TEMPORAL TOKEN SEQUENCE
       tokens = [f_0..f_{T-1}, d_0..d_{T-1}]  in R^(B x 2T x D)
   plus a learnable per-frame position embedding, a separate learnable
   per-delta position embedding, and a learnable frame-vs-delta type embedding.

4. TEMPORAL TRANSFORMER ENCODER
   2 pre-norm Transformer encoder layers (8 heads, GELU, FFN ratio 2) with a
   ``key_padding_mask`` built from frame availability: an absent year can never
   influence another token's attention weights.

5. MASKED DUAL POOLING + HEAD
       z = [ masked_mean(frame tokens) ; masked_mean(delta tokens) ]  in R^(2D)
       logits = Linear(Dropout(LayerNorm(z)))
   If a group is fully masked, its half is filled with zeros (never with a
   fabricated value), so T=1 degrades gracefully to the single-temporal case.

This lets the same trained weights serve (a) 3-frame multi-temporal inference,
(b) 1-frame inference on a year the model never saw, which is what the
future-year temporal validation protocols require.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

VARIANTS = {
    "swin_tiny": "swin_tiny_patch4_window7_224",
    "swin_small": "swin_small_patch4_window7_224",
}


class TemporalFusion(nn.Module):
    """Steps 2-5 of the architecture above."""

    def __init__(self, dim: int = 768, max_frames: int = 3, n_layers: int = 2,
                 nhead: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.dim = dim
        self.max_frames = max_frames
        self.frame_pos = nn.Parameter(torch.zeros(1, max_frames, dim))
        self.delta_pos = nn.Parameter(torch.zeros(1, max_frames, dim))
        # (2, 1, dim): index 0 = frame token, index 1 = delta token
        self.type_emb = nn.Parameter(torch.zeros(2, 1, dim))
        nn.init.trunc_normal_(self.frame_pos, std=0.02)
        nn.init.trunc_normal_(self.delta_pos, std=0.02)
        nn.init.trunc_normal_(self.type_emb, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=nhead, dim_feedforward=dim * 2, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(2 * dim)
        self.drop = nn.Dropout(dropout)

    @staticmethod
    def _masked_mean(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Mean over the time axis, ignoring masked slots (returns 0 if empty)."""
        m = mask.unsqueeze(-1).to(tokens.dtype)
        num = (tokens * m).sum(dim=1)
        den = m.sum(dim=1).clamp(min=1.0)
        return num / den

    def forward(self, frames: torch.Tensor, frame_mask: torch.Tensor
                ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """frames (B,T,D); frame_mask (B,T) float 0/1 -> z (B,2D)."""
        B, T, D = frames.shape
        T = min(T, self.max_frames)
        frames = frames[:, :T]
        frame_mask = frame_mask[:, :T]

        # --- step 2: temporal deltas, valid only where t-1 and t both exist ----
        deltas = torch.zeros_like(frames)
        if T > 1:
            deltas[:, 1:] = frames[:, 1:] - frames[:, :-1]
        delta_mask = torch.zeros_like(frame_mask)
        if T > 1:
            delta_mask[:, 1:] = frame_mask[:, 1:] * frame_mask[:, :-1]

        # --- step 3: token sequence -------------------------------------------
        tok = torch.cat([frames, deltas], dim=1)                       # (B,2T,D)
        tok = tok + torch.cat([self.frame_pos[:, :T], self.delta_pos[:, :T]], dim=1)
        tok = tok + torch.cat([self.type_emb[0].unsqueeze(0).expand(-1, T, -1),
                               self.type_emb[1].unsqueeze(0).expand(-1, T, -1)], dim=1)
        pad = torch.cat([frame_mask, delta_mask], dim=1) < 0.5         # True = ignore

        # --- step 4: temporal transformer -------------------------------------
        tok = self.encoder(tok, src_key_padding_mask=pad)

        # --- step 5: masked dual pooling --------------------------------------
        tf, td = tok[:, :T], tok[:, T:]
        zf = self._masked_mean(tf, frame_mask)
        zd = self._masked_mean(td, delta_mask)
        z = self.norm(torch.cat([zf, zd], dim=-1))
        return self.drop(z), {
            "frame_tokens": tf, "delta_tokens": td,
            "frame_embedding": zf, "delta_embedding": zd,
        }


class MultiTemporalSwin(nn.Module):
    """MTS: ``image (B,T,C,H,W)`` + mask ``(B,T)`` -> ``logits (B,num_classes)``."""

    def __init__(
        self,
        num_classes: int = 4,
        in_chans: int = 10,
        variant: str = "swin_tiny",
        pretrained: bool = True,
        img_size: int = 224,
        max_frames: int = 3,
        drop_path_rate: float = 0.1,
        dropout: float = 0.2,
        temporal_layers: int = 2,
        temporal_heads: int = 8,
        band_names: Optional[List[str]] = None,
        years: Optional[List[int]] = None,
    ) -> None:
        super().__init__()
        import timm

        model_name = VARIANTS.get(variant, variant)
        self.num_classes = num_classes
        self.in_chans = in_chans
        self.max_frames = max_frames
        try:
            self.backbone = timm.create_model(
                model_name, pretrained=pretrained, in_chans=in_chans,
                num_classes=0, img_size=img_size, drop_path_rate=drop_path_rate,
            )
            self.pretrained_state = "loaded" if pretrained else "none"
        except Exception as exc:
            self.backbone = timm.create_model(
                model_name, pretrained=False, in_chans=in_chans,
                num_classes=0, img_size=img_size, drop_path_rate=drop_path_rate,
            )
            self.pretrained_state = f"FAILED ({type(exc).__name__}) - random init"

        dim = int(getattr(self.backbone, "num_features", 768))
        self.fusion = TemporalFusion(dim, max_frames=max_frames,
                                     n_layers=temporal_layers,
                                     nhead=temporal_heads, dropout=dropout)
        self.head = nn.Linear(2 * dim, num_classes)
        self.input_spec: Dict[str, object] = {
            "task": "patch-level classification (multi-temporal)",
            "temporal": f"up to {max_frames} frames, availability-masked",
            "fusion": ("shared Swin encoder -> first-order temporal deltas -> "
                       "temporal Transformer over [frames; deltas] -> masked dual pooling"),
            "in_chans": in_chans,
            "patch_size": img_size,
            "band_names": band_names,
            "years": years,
            "backbone": model_name,
            "pretrained": self.pretrained_state,
            "feature_dim": dim,
        }

    def encode_frames(self, image: torch.Tensor) -> Tuple[torch.Tensor, int]:
        B, T, C, H, W = image.shape
        flat = image.reshape(B * T, C, H, W)
        feats = self.backbone(flat)
        feats = feats.reshape(B, T, -1)
        return feats, T

    def forward(
        self,
        image: torch.Tensor,
        temporal_mask: Optional[torch.Tensor] = None,
        return_embeddings: bool = False,
    ):
        if image.dim() != 5:
            raise ValueError(f"MTS expects (B,T,C,H,W) input, got {tuple(image.shape)}")
        feats, T = self.encode_frames(image)
        if temporal_mask is None:
            temporal_mask = torch.ones(feats.shape[0], T, device=feats.device)
        z, aux = self.fusion(feats, temporal_mask.float())
        logits = self.head(z)
        if return_embeddings:
            return logits, aux
        return logits


def build_model(cfg, num_classes: int, in_chans: int, **kwargs) -> MultiTemporalSwin:
    return MultiTemporalSwin(
        num_classes=num_classes,
        in_chans=in_chans,
        variant=kwargs.get("variant", "swin_tiny"),
        pretrained=kwargs.get("pretrained", True),
        img_size=cfg.patch_size,
        max_frames=cfg.temporal_frames,
        band_names=kwargs.get("band_names"),
        years=cfg.years,
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
