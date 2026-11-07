#!/usr/bin/env python
"""PHASE 5 - train the Swin Transformer LULC classifier.

Patch-level classification (one label per 224x224 window). Pretrained ImageNet
Swin with the stem adapted to N multispectral channels by timm's
``adapt_input_conv`` (weights repeated + rescaled); fresh classification head.

Commands
--------
    # verify the architecture without any data (works on CPU, ~30 s)
    python src/train_swin.py --smoke-test

    # same-year, spatially separated evaluation for 2015
    python src/train_swin.py --protocol spatial --anchor-year 2015

    # future-year temporal validation
    python src/train_swin.py --protocol temporal --train-years 2015 --test-year 2020
    python src/train_swin.py --protocol temporal --train-years 2015 2020 --test-year 2025

Outputs -> results/swin_transformer/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from georag.paths import bootstrap_import_path  # noqa: E402

bootstrap_import_path()

from georag.runner import (  # noqa: E402
    add_common_args,
    load_config,
    smoke_test,
    train_and_evaluate,
)
from models.swin_transformer.model import build_model  # noqa: E402

MODEL_KEY = "swin_transformer"
FRAME_SELECTION = "target"      # single-temporal baseline: the target year only


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--variant", default="swin_tiny",
                    choices=["swin_tiny", "swin_small", "swin_base"])
    args = ap.parse_args()
    args.single_temporal = True
    cfg = load_config(args)

    def builder(cfg, nc, ch, **kw):
        return build_model(cfg, nc, ch, variant=args.variant, **kw)

    if args.smoke_test:
        return smoke_test(builder, cfg, args, MODEL_KEY)

    train_and_evaluate(MODEL_KEY, builder, cfg, args,
                       frame_selection=FRAME_SELECTION, supports_year_frac=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
