"""Measure the physical units of the raster bands before Prithvi normalisation.

Prithvi-EO 2.0's published mean/std are only valid for reflectance x 10000
(HLS/Landsat surface-reflectance scaling). Guessing that would silently
invalidate every result, so this module MEASURES a window and reports what it
found, then maps that to an explicit configuration instruction.
"""
from __future__ import annotations

from typing import Dict

import numpy as np


def measure_window(path: str, window: int = 256) -> Dict[str, float]:
    """Value statistics of a central window of one raster band."""
    import rasterio
    from rasterio.windows import Window

    with rasterio.open(path) as ds:
        r0 = max(ds.height // 2 - window // 2, 0)
        c0 = max(ds.width // 2 - window // 2, 0)
        win = Window(c0, r0, min(window, ds.width), min(window, ds.height))
        arr = ds.read(1, window=win).astype(np.float64)
        if ds.nodata is not None:
            arr[arr == ds.nodata] = np.nan
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return {}
        return {
            "min": float(finite.min()),
            "median": float(np.median(finite)),
            "p95": float(np.percentile(finite, 95)),
            "max": float(finite.max()),
        }


def describe_units(cfg, manifest, bands) -> Dict[str, object]:
    """Print and return the measured band units plus an explicit verdict."""
    from georag.geo import resolve_band_paths  # single-year: (found, missing)

    print("\n[units] measuring spectral bands (central 256x256 window)")
    rows: Dict[str, Dict[str, float]] = {}
    for year in cfg.years:
        paths, missing = resolve_band_paths(manifest, year, bands)
        if missing:
            print(f"  {year}: cannot measure, missing {missing}")
            continue
        for b, p in paths.items():
            st = measure_window(p)
            if not st:
                continue
            rows[f"{year}/{b}"] = st
            print(f"  {year}/{b:<7} min={st['min']:>10.2f} median={st['median']:>10.2f} "
                  f"p95={st['p95']:>10.2f} max={st['max']:>12.2f}")

    if not rows:
        print("[units] no bands could be measured")
        return {"rows": {}, "verdict": "not measured"}

    med = float(np.median([r["median"] for r in rows.values()]))
    if med < 1.5:
        verdict = ("reflectance in 0..1 -> Prithvi needs reflectance x10000. Set "
                   'band_scale={"blue":10000,"green":10000,"red":10000,"nir":10000,'
                   '"swir1":10000,"swir2":10000} in configs/georag.json.')
    elif 200 <= med <= 20000:
        verdict = "reflectance x10000 -> matches Prithvi's expected units."
    else:
        verdict = ("ambiguous: median is not a reflectance scale. Confirm provenance "
                   "before fine-tuning, otherwise Prithvi's mean/std are meaningless.")
    print(f"[units] median across bands = {med:.3f} -> {verdict}")
    return {"rows": rows, "median": med, "verdict": verdict}
