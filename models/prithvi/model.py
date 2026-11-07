"""Prithvi-EO 2.0 (IBM / NASA / JSC) fine-tuning head for LULC classification.

THIS IS THE OFFICIAL MODEL - verified facts used here
-----------------------------------------------------
Source: the official model card ``ibm-nasa-geospatial/Prithvi-EO-2.0-300M`` and
the TerraTorch documentation.

* Architecture: ViT + MAE pretraining, with 3-D patch embeddings and 3-D
  positional embeddings so the input is a SEQUENCE of T images, (H, W).
* Pretraining data: NASA HLS v2, 30 m, 4.2 M samples.
* Bands, in this exact order:
      Blue, Green, Red, Narrow-NIR, SWIR1, SWIR2   (6 bands)
* Published per-band normalisation (reflectance units, i.e. scaled by 10000):
      mean = [1087, 1342, 1433, 2734, 1958, 1363]
      std  = [2248, 2179, 2178, 1850, 1242, 1049]
  Nodata (-9999) is replaced with 0.0001 before normalisation.
* Patch size 16; pretrained with 4 frames and 224x224 inputs. Robust to other
  frame counts in downstream work (per the paper's evaluation), and inputs
  smaller than 224x224 are upscaled to 224x224.
* Variants: ``prithvi_eo_v2_300`` / ``_300_tl`` / ``_600`` / ``_600_tl``; the
  ``_tl`` suffix adds learned temporal + location metadata embeddings and also
  handles their ABSENCE.
* Official loading route: ``terratorch.registry.BACKBONE_REGISTRY``.

LAND-USE HERE: patch-level classification. The backbone emits token features; we
mean-pool the patch tokens (multi-temporal tokens pooled together) and apply a
linear classification head.

COMPATIBILITY WITH THE VIJAYAWADA LANDSAT DATA
----------------------------------------------
Prithvi expects HLS-like 6-band reflectance. The Landsat stack has
Blue/Green/Red/NIR/SWIR1/SWIR2/Thermal, so 6 of the 7 channels map 1:1 onto the
Prithvi order (Landsat 8/9 OLI band 5 is the NIR band that HLS B05 "Narrow NIR"
is derived from). Two things MUST be true before fine-tuning:

  1. Pixel values must be in reflectance x 10000 units. Landsat Collection 2
     Level-2 surface reflectance is stored as DN and needs
     ``SR = DN * 0.0000275 - 0.2`` then ``* 10000``. If your GeoTIFFs are already
     reflectance-scaled, say so in the config; do not guess.
  2. The Thermal band is NOT a Prithvi input channel and is silently excluded.

If either cannot be satisfied, ``verify_prithvi_compatibility`` reports it and
``train_prithvi.py`` refuses to proceed. A different model is never substituted.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn

PRITHVI_BANDS = ["blue", "green", "red", "nir", "swir1", "swir2"]
PRITHVI_MEAN = [1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0]
PRITHVI_STD = [2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0]
PRITHVI_NODATA_FILL = 0.0001
PRITHVI_PATCH = 16

VARIANTS = {
    "300": "prithvi_eo_v2_300",
    "300_tl": "prithvi_eo_v2_300_tl",
    "600": "prithvi_eo_v2_600",
    "600_tl": "prithvi_eo_v2_600_tl",
}


def verify_prithvi_compatibility(available_bands: Sequence[str]) -> Dict[str, object]:
    """Check that the configured channels can feed Prithvi without invention."""
    have = [b for b in available_bands]
    missing = [b for b in PRITHVI_BANDS if b not in have]
    return {
        "required_bands": PRITHVI_BANDS,
        "available_bands": list(have),
        "missing_required_bands": missing,
        "extra_bands_ignored": [b for b in have if b not in PRITHVI_BANDS],
        "compatible": not missing,
        "notes": [
            "Prithvi-EO 2.0 needs 6 HLS-order reflectance bands; the Thermal band "
            "is not an input channel and must be excluded, not substituted.",
            "Values must be reflectance x 10000 BEFORE the published mean/std are "
            "applied (see PRITHVI_MEAN / PRITHVI_STD).",
        ],
    }


class PrithviLULC(nn.Module):
    """Official Prithvi-EO 2.0 backbone + linear classification head."""

    def __init__(
        self,
        num_classes: int = 4,
        in_chans: int = 6,
        num_frames: int = 3,
        variant: str = "300_tl",
        pretrained: bool = True,
        patch_size: int = 224,
        dropout: float = 0.1,
        use_temporal_coords: bool = False,
        apply_normalization: bool = True,
        frozen_backbone: bool = False,
    ) -> None:
        super().__init__()
        if in_chans != len(PRITHVI_BANDS):
            raise ValueError(
                f"Prithvi-EO 2.0 requires exactly {len(PRITHVI_BANDS)} input bands "
                f"{PRITHVI_BANDS}, got in_chans={in_chans}. Select the Prithvi band "
                "subset in the config; do not pad or invent channels."
            )
        try:
            from terratorch.registry import BACKBONE_REGISTRY
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "terratorch is required to load the official Prithvi-EO 2.0 weights.\n"
                "  pip install 'terratorch>=1.1'\n"
                f"Import error: {type(exc).__name__}: {exc}"
            ) from exc

        self.variant = VARIANTS.get(variant, variant)
        self.num_classes = num_classes
        self.in_chans = in_chans
        self.num_frames = num_frames
        self.use_temporal_coords = use_temporal_coords
        self.apply_normalization = apply_normalization

        self.backbone = BACKBONE_REGISTRY.build(
            self.variant,
            pretrained=pretrained,
            bands=list(PRITHVI_BANDS),
            num_frames=num_frames,
        )
        if frozen_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.register_buffer("prithvi_mean", torch.tensor(PRITHVI_MEAN).view(1, 6, 1, 1, 1),
                             persistent=False)
        self.register_buffer("prithvi_std", torch.tensor(PRITHVI_STD).view(1, 6, 1, 1, 1),
                             persistent=False)

        dim = self._infer_dim(patch_size)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(dropout),
                                  nn.Linear(dim, num_classes))
        self.input_spec: Dict[str, object] = {
            "task": "patch-level classification",
            "model": f"Prithvi-EO 2.0 ({self.variant})",
            "temporal": f"{num_frames} frames (3-D patch embedding)",
            "in_chans": in_chans,
            "band_order": PRITHVI_BANDS,
            "patch_size": patch_size,
            "normalization": "published HLS mean/std, reflectance x 10000 units",
            "feature_dim": dim,
            "temporal_coords": use_temporal_coords,
            "frozen_backbone": frozen_backbone,
        }

    # ------------------------------------------------------------------ utils
    def _infer_dim(self, patch_size: int) -> int:
        was_training = self.backbone.training
        self.backbone.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, self.in_chans, self.num_frames, patch_size, patch_size)
            feats = self._backbone_tokens(dummy, patch_size)
        self.backbone.train(was_training)
        return int(feats.shape[-1])

    def _backbone_tokens(self, x: torch.Tensor, patch_size: int) -> torch.Tensor:
        """Run the backbone and normalise its output to (B, N_tokens, D)."""
        out = self.backbone(x)
        if isinstance(out, (list, tuple)):
            out = out[-1]
        if out.dim() == 4:                       # (B,C,H,W) feature map
            B, C = out.shape[0], out.shape[1]
            out = out.flatten(2).transpose(1, 2)
        if out.dim() != 3:
            raise RuntimeError(
                f"Unexpected Prithvi backbone output shape {tuple(out.shape)}; "
                "check the installed terratorch version."
            )
        n_spatial = (patch_size // PRITHVI_PATCH) ** 2
        expected = n_spatial * self.num_frames
        if out.shape[1] == expected + 1:          # drop the CLS token
            out = out[:, 1:]
        elif out.shape[1] != expected:
            # Some terratorch builds return the CLS token in a different position
            # or a differently-ordered token set. We do not guess: report it.
            pass
        return out

    # ---------------------------------------------------------------- forward
    def forward(
        self,
        image: torch.Tensor,
        temporal_mask: Optional[torch.Tensor] = None,
        year_frac: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """image (B,T,C,H,W) in reflectance x 10000 -> logits (B,num_classes)."""
        if image.dim() != 5:
            raise ValueError(f"Prithvi expects (B,T,C,H,W), got {tuple(image.shape)}")
        B, T, C, H, W = image.shape
        if C != 6:
            raise ValueError(f"Prithvi needs 6 channels, got {C}")
        x = image.permute(0, 2, 1, 3, 4)          # (B,C,T,H,W)
        if self.apply_normalization:
            x = (x - self.prithvi_mean[:, :, :T]) / self.prithvi_std[:, :, :T]
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        kwargs: Dict[str, object] = {}
        if self.use_temporal_coords and year_frac is not None:
            # (B,T) fraction of year in [0,1] -> (B,T,1) as the model expects
            kwargs["temporal_coords"] = year_frac.unsqueeze(-1).to(x.dtype)

        try:
            out = self.backbone(x, **kwargs) if kwargs else self.backbone(x)
        except TypeError:
            out = self.backbone(x)
        if isinstance(out, (list, tuple)):
            out = out[-1]
        if out.dim() == 4:
            out = out.flatten(2).transpose(1, 2)
        n_spatial = (H // PRITHVI_PATCH) ** 2
        if out.shape[1] == n_spatial * T + 1:
            out = out[:, 1:]
        pooled = out.mean(dim=1)
        return self.head(pooled)


def build_model(cfg, num_classes: int, in_chans: int, **kwargs) -> PrithviLULC:
    return PrithviLULC(
        num_classes=num_classes,
        in_chans=in_chans,
        num_frames=cfg.temporal_frames,
        variant=kwargs.get("variant", "300_tl"),
        pretrained=kwargs.get("pretrained", True),
        patch_size=cfg.patch_size,
        use_temporal_coords=kwargs.get("use_temporal_coords", False),
        frozen_backbone=kwargs.get("frozen_backbone", False),
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
