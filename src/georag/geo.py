"""Raster discovery, georeferencing validation and windowed patch reading.

Design rule: this module NEVER resamples, reprojects or invents data. If two
rasters do not share a CRS/transform/shape it reports the mismatch and stops.
If a required band is missing it reports which one, so the caller can block.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.warp import transform as warp_transform

from .config import INDEX_BANDS, SPECTRAL_BANDS

RASTER_SUFFIXES = {".tif", ".tiff", ".vrt", ".img", ".jp2"}

# Filename-token -> logical band. Longer aliases first so "swir1" wins over "b1".
BAND_ALIASES: Dict[str, List[str]] = {
    "blue": ["blue", "sr_b2", "b02", "band2", "band_2", "b2", "blue_band"],
    "green": ["green", "sr_b3", "b03", "band3", "band_3", "b3", "green_band"],
    "red": ["red", "sr_b4", "b04", "band4", "band_4", "b4", "red_band"],
    "nir": ["nir_narrow", "narrow_nir", "nir", "sr_b5", "b05", "band5", "band_5", "b5"],
    "swir1": ["swir1", "swir_1", "swir-1", "sr_b6", "b06", "band6", "band_6", "b6"],
    "swir2": ["swir2", "swir_2", "swir-2", "sr_b7", "b07", "band7", "band_7", "b7"],
    "thermal": ["thermal", "lst", "st_b10", "b10", "b11", "band10", "band_10"],
    "ndvi": ["ndvi"],
    "ndbi": ["ndbi"],
    "ndwi": ["ndwi"],
}

YEAR_RE = re.compile(r"(19|20)\d{2}")


def _tokenise(stem: str) -> List[str]:
    return [t for t in re.split(r"[^a-z0-9]+", stem.lower()) if t]


def guess_band(filename: str) -> Optional[str]:
    """Best-effort band inference from a filename. Returns None if ambiguous."""
    tokens = set(_tokenise(Path(filename).stem))
    joined = Path(filename).stem.lower()
    hits: List[str] = []
    for band, aliases in BAND_ALIASES.items():
        for alias in aliases:
            if alias in tokens:
                hits.append(band)
                break
            # multi-word aliases joined by underscores never appear as one token
            if "_" in alias and alias.replace("_", "") in joined.replace("_", ""):
                hits.append(band)
                break
    # "b2" style tokens can collide with e.g. "b20"; require the alias to be a
    # whole token, which the check above already enforces.
    return hits[0] if len(hits) == 1 else None


def guess_year(filename: str) -> Optional[int]:
    m = YEAR_RE.findall(Path(filename).stem)
    years = [int(y) for y in re.findall(r"(?:19|20)\d{2}", Path(filename).stem)]
    years = [y for y in years if 1980 <= y <= 2100]
    return years[0] if len(years) == 1 else None


@dataclass
class RasterGrid:
    """Metadata of one raster, plus the derived pixel-size in map units."""

    path: str
    count: int
    height: int
    width: int
    dtype: str
    crs: Optional[str]
    transform: Tuple[float, float, float, float, float, float]
    nodata: Optional[float]
    scale: Optional[float] = None
    offset: Optional[float] = None
    band_description: Optional[str] = None

    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        t = self.transform
        left, top = t[2], t[5]
        right = left + t[0] * self.width
        bottom = top + t[4] * self.height
        return (left, bottom, right, top)

    @property
    def pixel_size(self) -> float:
        # transform is stored in GDAL order: (x0, px_w, rot_x, y0, rot_y, px_h)
        return float(abs(self.transform[1]))

    @property
    def pixel_height(self) -> float:
        return float(abs(self.transform[5]))

    def as_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["bounds"] = self.bounds
        d["crs_is_projected"] = self.crs_is_projected()
        return d

    def crs_is_projected(self) -> bool:
        if not self.crs:
            return False
        try:
            from pyproj import CRS
            return bool(CRS.from_user_input(self.crs).is_projected)
        except Exception:
            # EPSG:326xx / 327xx are UTM (projected); EPSG:4326 is geographic.
            return not ("4326" in str(self.crs) or "OGC:CRS84" in str(self.crs))


def read_grid_meta(path: Path | str, band: int = 1) -> RasterGrid:
    with rasterio.open(path) as ds:
        desc = None
        try:
            desc = ds.descriptions[band - 1] if ds.descriptions else None
        except Exception:
            desc = None
        return RasterGrid(
            path=str(Path(path)),
            count=ds.count,
            height=ds.height,
            width=ds.width,
            dtype=ds.dtypes[0],
            crs=str(ds.crs) if ds.crs else None,
            transform=tuple(float(v) for v in ds.transform.to_gdal()),
            nodata=ds.nodata,
            scale=getattr(ds, "scales", (None,))[band - 1] if getattr(ds, "scales", None) else None,
            offset=getattr(ds, "offsets", (None,))[band - 1] if getattr(ds, "offsets", None) else None,
            band_description=desc,
        )


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------
def scan_rasters(root: Path | str) -> List[Path]:
    root = Path(root)
    out: List[Path] = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in RASTER_SUFFIXES:
            if any(part.startswith(".") for part in p.relative_to(root).parts):
                continue
            out.append(p)
    return sorted(out)


def autodetect_manifest(root: Path | str, years: Sequence[int]) -> Dict[str, object]:
    """Build a candidate ``{year: {band: path}}`` manifest from filenames.

    The result is a *proposal*. Every entry is tagged with a confidence flag and
    the caller must confirm it (prepare_training_data.py prints it and refuses to
    train on unconfirmed guesses).
    """
    files = scan_rasters(root)
    proposal: Dict[str, Dict[str, object]] = {str(y): {} for y in years}
    unmatched: List[str] = []
    for f in files:
        band = guess_band(f.name)
        year = guess_year(f.name)
        if band is None or year is None or str(year) not in proposal:
            unmatched.append(str(f))
            continue
        entry = {"path": str(f), "confidence": "filename"}
        existing = proposal[str(year)].get(band)
        if existing is not None:
            entry["confidence"] = "ambiguous: multiple candidates"
            entry["alternatives"] = [existing["path"], str(f)]
        proposal[str(year)][band] = entry
    return {
        "root": str(Path(root)),
        "years": list(years),
        "bands": proposal,
        "unmatched_files": unmatched,
        "warning": (
            "Autodetected from filenames only. Confirm every path against the "
            "audit before training; wrong band/year pairing silently produces a "
            "scientifically invalid model."
        ),
    }


def load_manifest(path: Path | str) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def resolve_band_paths(
    manifest: Dict[str, object], year: int, bands: Sequence[str]
) -> Tuple[Dict[str, str], List[str]]:
    """Return ({band: path}, [missing bands]) for one year."""
    bands_obj = manifest.get("bands", {})
    year_obj = bands_obj.get(str(year), {}) if isinstance(bands_obj, dict) else {}
    found: Dict[str, str] = {}
    missing: List[str] = []
    for b in bands:
        entry = year_obj.get(b) if isinstance(year_obj, dict) else None
        if isinstance(entry, dict) and entry.get("path"):
            found[b] = str(entry["path"])
        elif isinstance(entry, str):
            found[b] = entry
        else:
            missing.append(b)
    return found, missing


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------
def compare_grids(grids: Dict[str, RasterGrid]) -> List[str]:
    """Return a list of alignment problems across a set of same-year rasters."""
    issues: List[str] = []
    ref_key = next(iter(grids))
    ref = grids[ref_key]
    for key, g in grids.items():
        if key == ref_key:
            continue
        if g.crs != ref.crs:
            issues.append(f"{key}: CRS {g.crs} != {ref.crs} (reference {ref_key})")
        if g.transform != ref.transform:
            issues.append(
                f"{key}: transform {g.transform} != {ref.transform} (reference {ref_key})"
            )
        if (g.height, g.width) != (ref.height, ref.width):
            issues.append(
                f"{key}: size {g.height}x{g.width} != "
                f"{ref.height}x{ref.width} (reference {ref_key})"
            )
    return issues


# ---------------------------------------------------------------------------
# Pixel <-> geographic coordinate helpers
# ---------------------------------------------------------------------------
def lonlat_to_rowcol(grid: RasterGrid, lon: float, lat: float) -> Tuple[float, float]:
    """Reproject EPSG:4326 lon/lat into the raster CRS and return (row, col)."""
    if grid.crs is None:
        raise ValueError(f"{grid.path} has no CRS; cannot validate coordinates.")
    if "4326" in str(grid.crs) or "CRS84" in str(grid.crs):
        x, y = lon, lat
    else:
        xs, ys = warp_transform("EPSG:4326", grid.crs, [lon], [lat])
        x, y = xs[0], ys[0]
    t = grid.transform  # GDAL order: [x0, px_w, rot_x, y0, rot_y, px_h]
    x0, px_w, _, y0, _, px_h = t
    col = (x - x0) / px_w
    row = (y - y0) / px_h
    return float(row), float(col)


def rowcol_to_lonlat(grid: RasterGrid, row: float, col: float) -> Tuple[float, float]:
    """Return (longitude, latitude) of the centre of pixel (row, col)."""
    x, y = projected_xy(grid, row, col)
    if "4326" in str(grid.crs) or "CRS84" in str(grid.crs):
        return x, y
    xs, ys = warp_transform(grid.crs, "EPSG:4326", [x], [y])
    return xs[0], ys[0]


def projected_xy(grid: RasterGrid, row: float, col: float) -> Tuple[float, float]:
    """Centre of pixel (row, col) in the raster CRS map units (metres for UTM)."""
    t = grid.transform
    x0, px_w, _, y0, _, px_h = t
    return x0 + (col + 0.5) * px_w, y0 + (row + 0.5) * px_h


# ---------------------------------------------------------------------------
# Windowed patch reading
# ---------------------------------------------------------------------------
def read_patch(
    path: Path | str,
    row: int,
    col: int,
    size: int,
    bands: Optional[Sequence[int]] = None,
    fill: float = np.nan,
    band_count: Optional[int] = None,
) -> np.ndarray:
    """Read a ``size x size`` window centred on (row, col) from a raster.

    Out-of-bounds area is filled with ``fill`` (NaN by default) - it is never
    wrapped, tiled or interpolated.
    """
    half = size // 2
    r0, c0 = int(row) - half, int(col) - half
    with rasterio.open(path) as ds:
        n = band_count or ds.count
        out = np.full((n if bands is None else len(bands), size, size), fill, dtype=np.float32)
        rr0, cc0 = max(r0, 0), max(c0, 0)
        rr1, cc1 = min(r0 + size, ds.height), min(c0 + size, ds.width)
        if rr1 <= rr0 or cc1 <= cc0:
            return out
        win = Window.from_slices((rr0, rr1), (cc0, cc1))
        idx = list(bands) if bands is not None else list(range(1, ds.count + 1))
        sub = ds.read(indexes=idx, window=win).astype(np.float32)
        nodata = ds.nodata
        if nodata is not None and not np.isnan(fill):
            pass
        if nodata is not None:
            sub[sub == np.float32(nodata)] = np.float32(fill)
        out[:, rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = sub
    return out


def count_valid(patch: np.ndarray) -> float:
    """Fraction of finite values over the whole (band, H, W) patch."""
    return float(np.isfinite(patch).mean())


def is_projected_crs(crs: Optional[str]) -> bool:
    if not crs:
        return False
    try:
        from pyproj import CRS
        return bool(CRS.from_user_input(crs).is_projected)
    except Exception:
        return "326" in str(crs) or "327" in str(crs)


def choose_area_crs(grid: RasterGrid) -> Tuple[str, bool]:
    """Pick the CRS for area calculations.

    Returns (crs_string, is_authoritative). A projected CRS with metre units is
    authoritative; a geographic CRS falls back to EPSG:3857 with a warning
    because it is NOT an equal-area projection.
    """
    if is_projected_crs(grid.crs):
        return str(grid.crs), True
    return "EPSG:3857", False
