"""Swin Transformer for LULC classification.

TASK TYPE
---------
This is PATCH-LEVEL IMAGE CLASSIFICATION, not semantic segmentation. Each
training sample is one labelled pixel; we crop a ``patch_size x patch_size``
window centred on that pixel, predict one class for the whole window, and attach
the prediction to the CENTRE pixel when building maps. All four models in this
project use this same protocol, which is what makes their metrics comparable.

WHY CLASSIFICATION (and not a U-Net decoder)
--------------------------------------------
The audit dataset provides point labels (row, col, class_id), not dense label
masks. A segmentation decoder needs dense masks; synthesising them from point
labels would mean assuming that every pixel in a patch has the centre pixel's
class - an assumption the dataset does not support. Classification uses only the
information the labels actually contain.

PRETRAINED WEIGHTS AND MULTISPECTRAL ADAPTATION
-----------------------------------------------
``timm.create_model(..., in_chans=N, pretrained=True)`` calls timm's
``adapt_input_conv``: it repeats the 3-channel ImageNet patch-embedding kernel
until it covers N channels and rescales it so the expected activation magnitude
is preserved. That is the standard, documented way to adapt a 3-channel Swin stem
to multispectral input without inventing bands. The classifier head is replaced
with a fresh ``num_classes`` head.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn

VARIANTS = {
    "swin_tiny": "swin_tiny_patch4_window7_224",
    "swin_small": "swin_small_patch4_window7_224",
    "swin_base": "swin_base_patch4_window7_224",
}


class SwinLULC(nn.Module):
    """``image (B,T,C,H,W)`` -> ``logits (B,num_classes)``.

    The temporal axis is accepted but only index 0 is used: this is the
    single-temporal baseline. It is deliberately fed the same tensors as the
    multi-temporal model so the comparison is controlled.
    """

    def __init__(
        self,
        num_classes: int = 4,
        in_chans: int = 10,
        variant: str = "swin_tiny",
        pretrained: bool = True,
        img_size: int = 224,
        drop_path_rate: float = 0.1,
        dropout: float = 0.2,
        band_names: Optional[List[str]] = None,
    ) -> None:
        super().__init__()
        import timm

        model_name = VARIANTS.get(variant, variant)
        self.variant = model_name
        self.num_classes = num_classes
        self.in_chans = in_chans
        try:
            self.backbone = timm.create_model(
                model_name, pretrained=pretrained, in_chans=in_chans,
                num_classes=0, img_size=img_size, drop_path_rate=drop_path_rate,
            )
            self.pretrained_state = "loaded" if pretrained else "none"
        except Exception as exc:  # no offline weights / no internet
            self.backbone = timm.create_model(
                model_name, pretrained=False, in_chans=in_chans,
                num_classes=0, img_size=img_size, drop_path_rate=drop_path_rate,
            )
            self.pretrained_state = f"FAILED ({type(exc).__name__}: {exc}) - random init"

        feat_dim = int(getattr(self.backbone, "num_features", 768))
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, num_classes),
        )
        self.input_spec: Dict[str, object] = {
            "task": "patch-level classification",
            "temporal": "single (first frame)",
            "in_chans": in_chans,
            "patch_size": img_size,
            "band_names": band_names,
            "backbone": model_name,
            "pretrained": self.pretrained_state,
            "feature_dim": feat_dim,
        }

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, image: torch.Tensor, temporal_mask: Optional[torch.Tensor] = None):
        x = image[:, 0] if image.dim() == 5 else image
        return self.head(self.forward_features(x))


def build_model(cfg, num_classes: int, in_chans: int, **kwargs) -> SwinLULC:
    return SwinLULC(
        num_classes=num_classes,
        in_chans=in_chans,
        variant=kwargs.get("variant", "swin_tiny"),
        pretrained=kwargs.get("pretrained", True),
        img_size=cfg.patch_size,
        band_names=kwargs.get("band_names"),
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
