"""Temporal change analysis: transition matrices, area maths, GeoTIFF export.

IMPORTANT SCIENTIFIC CAVEAT
---------------------------
Everything this module produces describes MODEL PREDICTIONS. It is not measured
land-use change. Land-use change conclusions stay provisional until the source
imagery, label codebook, radiometric calibration and QA/cloud-masking provenance
flagged in the dataset audit are resolved.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import CLASS_MAP
from .geo import RasterGrid


# ---------------------------------------------------------------------------
# Pixel area
# ---------------------------------------------------------------------------
def pixel_area_km2(grid: RasterGrid) -> Tuple[float, str]:
    """Area of one pixel in km^2, plus a note on how authoritative it is."""
    crs = str(grid.crs or "")
    if grid.crs_is_projected() or any(k in crs for k in ("326", "327", "3857")):
        px = grid.pixel_size
        py = grid.pixel_height
        return (px * py) / 1e6, "pixel size from a projected CRS (metres)"
    # geographic raster: use geodesic area of one pixel at the raster's centre
    try:
        from pyproj import Geod
        g = Geod(ellps="WGS84")
        b = grid.bounds
        lon0, lat0 = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        dlon = abs(grid.transform[0])
        dlat = abs(grid.transform[5])
        lons = [lon0, lon0 + dlon, lon0 + dlon, lon0]
        lats = [lat0, lat0, lat0 + dlat, lat0 + dlat]
        area, _ = g.polygon_area_perimeter(lons, lats)
        return abs(area) / 1e6, "geodesic pixel area at raster centre"
    except Exception:
        return float("nan"), "UNKNOWN: geographic CRS without pyproj"


# ---------------------------------------------------------------------------
# Transition matrix
# ---------------------------------------------------------------------------
def transition_matrix(before: np.ndarray, after: np.ndarray,
                      class_ids: Sequence[int] = (0, 1, 2, 3, 4)) -> np.ndarray:
    """Counts of ``before[i] -> after[j]`` over valid pixels only."""
    ids = list(class_ids)
    idx = {c: i for i, c in enumerate(ids)}
    n = len(ids)
    m = np.zeros((n, n), dtype=np.int64)
    b = before.ravel()
    a = after.ravel()
    valid = np.isin(b, ids) & np.isin(a, ids)
    if not valid.any():
        return m
    bi = np.array([idx[int(v)] for v in b[valid]])
    ai = np.array([idx[int(v)] for v in a[valid]])
    np.add.at(m, (bi, ai), 1)
    return m


def change_detection_map(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """0 = no change, 1..255 = changed (value = before class, kept for styling)."""
    out = np.zeros(before.shape, dtype=np.uint8)
    valid = (before >= 0) & (after >= 0) & (before <= 4) & (after <= 4)
    changed = valid & (before != after)
    out[changed] = before[changed].astype(np.uint8) + 1
    return out


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
def transition_table(trans: np.ndarray, area_km2_per_px: float,
                     class_ids: Sequence[int] = (0, 1, 2, 3, 4)) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for i, ci in enumerate(class_ids):
        for j, cj in enumerate(class_ids):
            n = int(trans[i, j])
            if n == 0:
                continue
            rows.append({
                "from_id": ci, "from_class": CLASS_MAP[ci],
                "to_id": cj, "to_class": CLASS_MAP[cj],
                "pixels": n,
                "area_km2": n * area_km2_per_px,
                "persistence": ci == cj,
            })
    rows.sort(key=lambda r: r["pixels"], reverse=True)
    return rows


def class_area_table(maps: Dict[int, np.ndarray], area_km2_per_px: float,
                     class_ids: Sequence[int] = (0, 1, 2, 3, 4)) -> List[Dict[str, object]]:
    years = sorted(maps)
    rows: List[Dict[str, object]] = []
    for cid in class_ids:
        row: Dict[str, object] = {"class_id": cid, "class_name": CLASS_MAP[cid]}
        prev = None
        for y in years:
            n = int((maps[y] == cid).sum())
            km2 = n * area_km2_per_px
            row[f"area_km2_{y}"] = round(km2, 4)
            row[f"pixels_{y}"] = n
        if len(years) >= 2:
            first, last = years[0], years[-1]
            row[f"delta_km2_{first}_{last}"] = round(
                float(row[f"area_km2_{last}"]) - float(row[f"area_km2_{first}"]), 4)
            base = float(row[f"area_km2_{first}"])
            row[f"pct_change_{first}_{last}"] = (
                round(100.0 * (float(row[f"area_km2_{last}"]) - base) / base, 3)
                if base > 0 else None)
        rows.append(row)
    return rows


def headline_changes(trans: np.ndarray, area_km2_per_px: float,
                     class_ids: Sequence[int] = (0, 1, 2, 3, 4)) -> Dict[str, object]:
    """The named analyses requested for GeoRAG.

    Built-up expansion = net gain of Urban (2).
    Vegetation loss   = net loss of Vegetation (4).
    Waterbody change  = net change of Water (1).
    Open-land         = net change of Soil (3).
    """
    idx = {c: i for i, c in enumerate(class_ids)}
    tot = trans.sum(axis=0)
    net = {}
    for name, cid in (("water", 1), ("urban", 2), ("soil", 3), ("vegetation", 4)):
        i = idx[cid]
        inflow = int(trans[:, i].sum() - trans[i, i])
        outflow = int(trans[i, :].sum() - trans[i, i])
        net[name] = {
            "gross_gain_pixels": inflow,
            "gross_loss_pixels": outflow,
            "net_change_pixels": inflow - outflow,
            "net_change_km2": (inflow - outflow) * area_km2_per_px,
        }
    veg_to_urban = int(trans[idx[4], idx[2]])
    return {
        "built_up_expansion": net["urban"],
        "vegetation_change": net["vegetation"],
        "waterbody_change": net["water"],
        "open_land_change": net["soil"],
        "vegetation_to_urban": {
            "pixels": veg_to_urban,
            "area_km2": veg_to_urban * area_km2_per_px,
        },
        "total_pixels_compared": int(tot.sum()),
        "caveat": ("Model-prediction transition counts. Not verified ground-truth "
                   "land-use change; see dataset audit limitations."),
    }


# ---------------------------------------------------------------------------
# GeoTIFF export
# ---------------------------------------------------------------------------
def write_lulc_geotiff(path: Path | str, array: np.ndarray, grid: RasterGrid,
                       dtype: str = "uint8") -> str:
    """Write a class-id raster with the reference grid's CRS and transform."""
    import rasterio
    from rasterio.transform import Affine

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = grid.transform  # GDAL order
    transform = Affine(t[1], t[2], t[0], t[4], t[5], t[3])
    with rasterio.open(
        path, "w", driver="GTiff", height=array.shape[0], width=array.shape[1],
        count=1, dtype=dtype, crs=grid.crs, transform=transform,
        nodata=255, compress="lzw", tiled=True,
    ) as dst:
        dst.write(array.astype(dtype), 1)
        dst.set_band_description(1, "LULC class id (0=Background,1=Water,2=Urban,3=Soil,4=Vegetation)")
    return str(path)


def read_class_raster(path: Path | str) -> Tuple[np.ndarray, RasterGrid]:
    import rasterio
    from .geo import read_grid_meta
    with rasterio.open(path) as ds:
        arr = ds.read(1)
    return arr, read_grid_meta(path)
