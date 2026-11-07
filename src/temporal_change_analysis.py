#!/usr/bin/env python
"""PHASE 10b - GeoRAG temporal change analysis on the predicted LULC maps.

Reads ``predictions/<model>/lulc_<year>.tif`` and computes, in a projected CRS
with metric pixel areas:

  * land-use transition matrices (2015->2020, 2020->2025, 2015->2025)
  * built-up expansion, vegetation loss, waterbody change, open-land conversion
  * vegetation -> urban transition
  * change-detection rasters
  * area budgets in km^2

Commands
--------
    python src/temporal_change_analysis.py --model swin_transformer
    python src/temporal_change_analysis.py --model mts --years 2015 2020 2025

Outputs
-------
    results/<model>/temporal/transition_<a>_<b>.csv
    results/<model>/temporal/class_areas.csv
    results/<model>/temporal/headline_changes.json
    maps/<model>/change_<a>_<b>.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from georag.paths import MAPS_DIR, PREDICTIONS_DIR, RESULTS_DIR, bootstrap_import_path, ensure_dirs, rel  # noqa: E402

bootstrap_import_path()

from georag.config import CLASS_MAP  # noqa: E402
from georag.plotting import plot_transition_matrix  # noqa: E402
from georag.temporal import (  # noqa: E402
    change_detection_map,
    class_area_table,
    headline_changes,
    pixel_area_km2,
    read_class_raster,
    transition_matrix,
    transition_table,
    write_lulc_geotiff,
)

CAVEAT = ("These are transitions between MODEL PREDICTIONS, not verified land-use "
          "change. Source imagery calibration and QA/cloud-masking provenance are "
          "incomplete per the dataset audit, so no scientific land-use change "
          "conclusion should be drawn from these numbers yet.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True,
                    choices=["swin_transformer", "mts", "dla_lvit", "prithvi"])
    ap.add_argument("--years", nargs="*", type=int, default=None)
    args = ap.parse_args()

    ensure_dirs()
    pred_dir = PREDICTIONS_DIR / args.model
    if not pred_dir.exists():
        raise SystemExit(f"No predictions for {args.model}. Run predict_lulc.py first.")

    available = sorted(int(p.stem.split("_")[-1]) for p in pred_dir.glob("lulc_*.tif"))
    years = args.years or available
    missing = [y for y in years if not (pred_dir / f"lulc_{y}.tif").exists()]
    if missing:
        raise SystemExit(f"Missing prediction rasters for {missing}. "
                         f"Run: python src/predict_lulc.py --models {args.model}")

    maps: Dict[int, np.ndarray] = {}
    grid = None
    for y in years:
        arr, g = read_class_raster(pred_dir / f"lulc_{y}.tif")
        maps[y] = arr
        grid = grid or g
    area_px, area_src = pixel_area_km2(grid)
    print(f"[area] {area_px:.8f} km2/pixel  ({area_src})")
    if not grid.crs_is_projected():
        print("[area] WARNING: CRS is not projected; treat areas as approximate.")

    out_dir = RESULTS_DIR / args.model / "temporal"
    out_dir.mkdir(parents=True, exist_ok=True)

    areas = class_area_table(maps, area_px)
    pd.DataFrame(areas).to_csv(out_dir / "class_areas.csv", index=False)
    print("\n[areas] km2 by class and year")
    show_cols = [c for c in pd.DataFrame(areas).columns if c.startswith("area_km2") or c in
                 ("class_id", "class_name")]
    print(pd.DataFrame(areas)[show_cols].to_string(index=False))

    all_headlines: Dict[str, object] = {}
    for a, b in zip(years[:-1], years[1:]):
        print(f"\n[transition] {a} -> {b}")
        trans = transition_matrix(maps[a], maps[b], class_ids=(0, 1, 2, 3, 4))
        rows = transition_table(trans, area_px)
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / f"transition_{a}_{b}.csv", index=False)
        top = [r for r in rows if not r["persistence"]][:8]
        print(pd.DataFrame(top)[["from_class", "to_class", "pixels", "area_km2"]].to_string(index=False))

        heads = headline_changes(trans, area_px)
        all_headlines[f"{a}_{b}"] = heads
        plot_transition_matrix(
            trans, [CLASS_MAP[i] for i in range(5)],
            out_dir / f"transition_{a}_{b}.png", f"{args.model}: {a} -> {b} (predictions)",
        )

        changed = change_detection_map(maps[a], maps[b])
        tif = MAPS_DIR / args.model / f"change_{a}_{b}.tif"
        write_lulc_geotiff(tif, changed, grid, dtype="uint8")
        n_changed = int((changed > 0).sum())
        print(f"[change] {n_changed:,} changed pixels = "
              f"{n_changed * area_px:,.2f} km2  -> {rel(tif)}")

    if len(years) >= 3:
        a, b = years[0], years[-1]
        trans = transition_matrix(maps[a], maps[b], class_ids=(0, 1, 2, 3, 4))
        pd.DataFrame(transition_table(trans, area_px)).to_csv(
            out_dir / f"transition_{a}_{b}.csv", index=False)
        all_headlines[f"{a}_{b}"] = headline_changes(trans, area_px)
        plot_transition_matrix(
            trans, [CLASS_MAP[i] for i in range(5)],
            out_dir / f"transition_{a}_{b}.png", f"{args.model}: {a} -> {b} (predictions)",
        )

    all_headlines["caveat"] = CAVEAT
    all_headlines["model"] = args.model
    all_headlines["pixel_area_km2"] = area_px
    with open(out_dir / "headline_changes.json", "w", encoding="utf-8") as fh:
        json.dump(all_headlines, fh, indent=2, default=str)

    first, last = years[0], years[-1]
    h = all_headlines.get(f"{first}_{last}", {})
    if isinstance(h, dict) and "built_up_expansion" in h:
        print(f"\n=== {args.model}: {first} -> {last} (MODEL PREDICTIONS) ===")
        for label, key in (("Built-up expansion", "built_up_expansion"),
                           ("Vegetation change", "vegetation_change"),
                           ("Waterbody change", "waterbody_change"),
                           ("Open-land change", "open_land_change")):
            d = h[key]
            print(f"  {label:<20} net {d['net_change_km2']:+,.2f} km2 "
                  f"(+{d['gross_gain_pixels']:,} / -{d['gross_loss_pixels']:,} px)")
        v2u = h["vegetation_to_urban"]
        print(f"  {'Veg -> Urban':<20} {v2u['area_km2']:,.2f} km2 ({v2u['pixels']:,} px)")
        print(f"\n  NOTE: {CAVEAT}")

    print(f"\n[done] {rel(out_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
