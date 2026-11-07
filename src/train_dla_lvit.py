#!/usr/bin/env python
"""PHASE 7 - train the Dual-Level Attention Lightweight ViT (DLA-LViT).

Proposed architecture defined in models/dla_lvit/model.py: spatial attention with
spatially-reduced keys/values (level 1) interleaved with squeeze-excitation
channel attention (level 2). Trained from scratch - it has no ImageNet weights.

Commands
--------
    python src/train_dla_lvit.py --smoke-test
    python src/train_dla_lvit.py --protocol spatial --anchor-year 2015
    python src/train_dla_lvit.py --protocol temporal --train-years 2015 --test-year 2025

Outputs -> results/dla_lvit/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from georag.paths import bootstrap_import_path  # noqa: E402

bootstrap_import_path()

from georag.runner import add_common_args, load_config, smoke_test, train_and_evaluate  # noqa: E402
from models.dla_lvit.model import build_model  # noqa: E402

MODEL_KEY = "dla_lvit"
FRAME_SELECTION = "target"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--dims", nargs=4, type=int, default=[64, 128, 256, 384])
    ap.add_argument("--depths", nargs=4, type=int, default=[2, 2, 4, 2])
    args = ap.parse_args()
    args.single_temporal = True
    args.no_pretrained = True          # nothing to load: trained from scratch
    cfg = load_config(args)

    def builder(cfg, nc, ch, **kw):
        return build_model(cfg, nc, ch, dims=tuple(args.dims), depths=tuple(args.depths),
                           band_names=kw.get("band_names"))

    if args.smoke_test:
        return smoke_test(builder, cfg, args, MODEL_KEY)

    train_and_evaluate(MODEL_KEY, builder, cfg, args, frame_selection=FRAME_SELECTION)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
