#!/usr/bin/env python
"""PHASE 8 - fine-tune the official Prithvi-EO 2.0 foundation model.

Requires ``pip install "terratorch>=1.1"``. The official backbone is loaded
through ``terratorch.registry.BACKBONE_REGISTRY``; no other model is ever
substituted. Verified contract (official model card):

    bands      Blue, Green, Red, Narrow-NIR, SWIR1, SWIR2   (HLS v2 order)
    patch size 16, trained at 224x224 with 4 frames
    mean       [1087, 1342, 1433, 2734, 1958, 1363]   (reflectance x 10000)
    std        [2248, 2179, 2178, 1850, 1242, 1049]
    nodata     -9999 -> 0.0001 before normalisation

Because those mean/std values are only meaningful in reflectance x 10000 units,
this script MEASURES your data first and tells you what it found.

Commands
--------
    python src/train_prithvi.py --smoke-test          # needs terratorch + weights
    python src/train_prithvi.py --protocol spatial --anchor-year 2020
    python src/train_prithvi.py --protocol temporal --train-years 2015 --test-year 2025

Outputs -> results/prithvi/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from georag.paths import bootstrap_import_path  # noqa: E402

bootstrap_import_path()

from georag.runner import (  # noqa: E402
    add_common_args,
    load_config,
    load_manifest,
    resolve_band_paths,
    smoke_test,
    train_and_evaluate,
)
from models.prithvi.model import PRITHVI_BANDS, build_model, verify_prithvi_compatibility  # noqa: E402

MODEL_KEY = "prithvi"
FRAME_SELECTION = "upto_target"


def measure_units(cfg, manifest) -> None:
    """Report the measured value range so reflectance scaling is a stated fact."""
    from georag.prepare_units import describe_units
    describe_units(cfg, manifest, PRITHVI_BANDS)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--variant", default="300_tl",
                    choices=["300", "300_tl", "600", "600_tl"])
    ap.add_argument("--frozen-backbone", action="store_true",
                    help="linear probe: freeze the pretrained encoder")
    ap.add_argument("--use-temporal-coords", action="store_true",
                    help="pass normalised year coordinates to the TL variant")
    args = ap.parse_args()
    cfg = load_config(args)

    # Prithvi needs the 6 HLS-order bands; the Thermal band is not an input.
    check = verify_prithvi_compatibility(cfg.input_bands)
    if not check["compatible"]:
        print("[FATAL] Prithvi-EO 2.0 cannot be fed from the current channel list.")
        print(f"  required: {check['required_bands']}")
        print(f"  available: {check['available_bands']}")
        print(f"  missing:   {check['missing_required_bands']}")
        print("Set cfg.input_bands to the 6 HLS-order bands in configs/georag.json "
              "and make sure those rasters exist for every year.")
        return 2

    cfg.input_bands = list(PRITHVI_BANDS)
    cfg.temporal_frames = min(cfg.temporal_frames, len(cfg.years))

    def builder(cfg, nc, ch, **kw):
        return build_model(cfg, nc, ch, variant=args.variant,
                           pretrained=kw.get("pretrained", True),
                           use_temporal_coords=args.use_temporal_coords,
                           frozen_backbone=args.frozen_backbone)

    if args.smoke_test:
        return smoke_test(builder, cfg, args, MODEL_KEY)

    try:
        measure_units(cfg, load_manifest(cfg))
    except Exception as exc:
        print(f"[units] could not measure raster values: {type(exc).__name__}: {exc}")

    train_and_evaluate(MODEL_KEY, builder, cfg, args, frame_selection=FRAME_SELECTION,
                       supports_year_frac=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
