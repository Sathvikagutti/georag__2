#!/usr/bin/env python
"""PHASE 6 - train the Multi-Temporal Swin Transformer (MTS).

Custom architecture (see models/mts/model.py): a shared Swin encoder per
timestep, first-order temporal delta tokens, a temporal Transformer with
availability masking, and masked dual pooling.

Frames fed to the model are always all years up to and including the target year,
so the model never sees the future and a 1-frame inference degrades gracefully.

Commands
--------
    python src/train_mts.py --smoke-test
    python src/train_mts.py --protocol spatial --anchor-year 2020
    python src/train_mts.py --protocol temporal --train-years 2015 --test-year 2025

Outputs -> results/mts/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from georag.paths import bootstrap_import_path  # noqa: E402

bootstrap_import_path()

from georag.runner import add_common_args, load_config, smoke_test, train_and_evaluate  # noqa: E402
from models.mts.model import build_model  # noqa: E402

MODEL_KEY = "mts"
FRAME_SELECTION = "upto_target"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--variant", default="swin_tiny", choices=["swin_tiny", "swin_small"])
    ap.add_argument("--temporal-layers", type=int, default=2)
    ap.add_argument("--temporal-heads", type=int, default=8)
    args = ap.parse_args()
    cfg = load_config(args)

    def builder(cfg, nc, ch, **kw):
        from models.mts.model import MultiTemporalSwin
        return MultiTemporalSwin(
            num_classes=nc, in_chans=ch, variant=args.variant,
            pretrained=kw.get("pretrained", True), img_size=cfg.patch_size,
            max_frames=cfg.temporal_frames, temporal_layers=args.temporal_layers,
            temporal_heads=args.temporal_heads, band_names=kw.get("band_names"),
            years=cfg.years,
        )

    if args.smoke_test:
        return smoke_test(builder, cfg, args, MODEL_KEY)

    train_and_evaluate(MODEL_KEY, builder, cfg, args, frame_selection=FRAME_SELECTION)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
