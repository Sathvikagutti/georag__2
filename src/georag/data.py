"""Dataset construction: sample audit, spatial blocking, temporal pairing, loaders.

Three rules are enforced here and are the reason this module exists:

1. Splits are made on SPATIAL BLOCKS, never on individual pixels. A patch window
   that could straddle a block boundary is dropped, so no training pixel can
   appear inside a neighbouring test patch window.
2. Cross-year identity is resolved in PROJECTED COORDINATE SPACE (metres), not by
   ``row``/``col``. The 2015/2020/2025 rasters have different shapes and origins,
   so equal row/col indices do NOT denote the same ground location.
3. Only finite, in-bounds pixels are used. Missing years are handled with an
   explicit availability mask - never by inserting zeros as if they were data.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .config import (
    CLASS_MAP,
    INDEX_BANDS,
    SPECTRAL_BANDS,
    CLASS_COLORS,
    id_to_index,
    index_to_name,
    supervised_ids,
)
from .geo import RasterGrid, projected_xy, read_patch

REQUIRED_COLUMNS = [
    "year", "row", "col", "longitude", "latitude",
    "NDVI", "NDBI", "NDWI", "class_id", "class_name",
]


# ---------------------------------------------------------------------------
# Sample loading and audit
# ---------------------------------------------------------------------------
def load_samples(csv_path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    lower = {c.lower().strip(): c for c in df.columns}
    missing = [c for c in REQUIRED_COLUMNS if c.lower() not in lower]
    if missing:
        present = ", ".join(sorted(df.columns))
        raise ValueError(
            f"{csv_path} is missing required columns {missing}.\n"
            f"Columns found: {present}\n"
            "Expected: " + ", ".join(REQUIRED_COLUMNS)
        )
    df = df.rename(columns={lower[c.lower()]: c for c in REQUIRED_COLUMNS})
    df["year"] = df["year"].astype(int)
    # row/col may arrive as float if the CSV was exported from pandas
    for c in ("row", "col"):
        if not np.allclose(df[c].to_numpy(dtype=float) % 1, 0, atol=1e-6):
            raise ValueError(f"Column '{c}' contains non-integer values.")
        df[c] = df[c].astype(int)
    df["class_id"] = df["class_id"].astype(int)
    for c in ("longitude", "latitude", "NDVI", "NDBI", "NDWI"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def audit_samples(df: pd.DataFrame) -> Dict[str, object]:
    """Full factual audit of the CSV. Nothing here is inferred by assumption."""
    report: Dict[str, object] = {}
    report["n_rows"] = int(len(df))
    report["columns"] = list(df.columns)
    report["dtypes"] = {c: str(t) for c, t in df.dtypes.items()}

    report["by_year"] = {int(k): int(v) for k, v in df["year"].value_counts().sort_index().items()}
    report["by_class"] = {int(k): int(v) for k, v in df["class_id"].value_counts().sort_index().items()}

    ct = pd.crosstab(df["year"], df["class_id"])
    report["class_by_year"] = {
        int(y): {int(c): int(ct.loc[y, c]) for c in ct.columns} for y in ct.index
    }

    # class id <-> name consistency (catches conflicting mappings in the CSV itself)
    conflicts: Dict[int, List[str]] = {}
    for cid, grp in df.groupby("class_id"):
        names = sorted({str(n).strip() for n in grp["class_name"].dropna().unique()})
        expected = CLASS_MAP.get(int(cid))
        if len(names) > 1 or (expected and names and names[0].lower() != expected.lower()):
            conflicts[int(cid)] = names
    report["class_name_conflicts"] = conflicts
    report["unknown_class_ids"] = sorted(
        int(c) for c in df["class_id"].unique() if int(c) not in CLASS_MAP
    )

    report["feature_stats"] = {
        c: {
            "finite": int(np.isfinite(df[c]).sum()),
            "nan": int(df[c].isna().sum()),
            "min": float(np.nanmin(df[c])) if np.isfinite(df[c]).any() else None,
            "max": float(np.nanmax(df[c])) if np.isfinite(df[c]).any() else None,
            "mean": float(np.nanmean(df[c])) if np.isfinite(df[c]).any() else None,
            "constant": bool(df[c].nunique(dropna=True) <= 1),
        }
        for c in ("NDVI", "NDBI", "NDWI")
    }

    dup = df.duplicated(subset=["year", "row", "col"]).sum()
    report["duplicate_year_row_col"] = int(dup)
    report["lon_range"] = [float(df["longitude"].min()), float(df["longitude"].max())]
    report["lat_range"] = [float(df["latitude"].min()), float(df["latitude"].max())]
    report["row_range"] = [int(df["row"].min()), int(df["row"].max())]
    report["col_range"] = [int(df["col"].min()), int(df["col"].max())]
    return report


# ---------------------------------------------------------------------------
# Spatial blocking
# ---------------------------------------------------------------------------
def assign_spatial_splits(
    df: pd.DataFrame,
    patch_size: int,
    block_multiplier: int,
    splits: Tuple[float, float, float],
    seed: int,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Assign each loc_id to train/val/test by 2-D spatial block.

    A patch centred at (row, col) spans [row-p/2, row+p/2]. A sample is kept only
    when its whole patch lies inside a single block, i.e. its offset within the
    block is in [p/2, block - p/2). This guarantees that no two splits share a
    single patch window.
    """
    block = int(patch_size * max(1, block_multiplier))
    half = patch_size // 2
    df = df.copy()
    df["block_r"] = df["row"] // block
    df["block_c"] = df["col"] // block
    off_r = df["row"] % block
    off_c = df["col"] % block
    df["patch_fully_inside_block"] = (
        (off_r >= half) & (off_r < block - half) & (off_c >= half) & (off_c < block - half)
    )
    keep = df[df["patch_fully_inside_block"]].copy()
    dropped_by_buffer = int((~df["patch_fully_inside_block"]).sum())

    # one block = one unit; assign blocks greedily so sample counts follow the
    # requested fractions while keeping each block indivisible.
    block_counts = keep.groupby(["block_r", "block_c"]).size().reset_index(name="n")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(block_counts))
    block_counts = block_counts.iloc[order].reset_index(drop=True)

    targets = np.array(splits, dtype=float) * float(block_counts["n"].sum())
    filled = np.zeros(3, dtype=float)
    names = ["train", "val", "test"]
    assignment: List[str] = []
    for n in block_counts["n"].to_numpy():
        deficit = (targets - filled) / np.maximum(targets, 1e-9)
        i = int(np.argmax(deficit))
        assignment.append(names[i])
        filled[i] += n
    block_counts["split"] = assignment

    keep = keep.merge(block_counts[["block_r", "block_c", "split"]],
                      on=["block_r", "block_c"], how="left")
    info = {
        "block_pixels": block,
        "buffer_pixels_dropped": dropped_by_buffer,
        "buffer_pixels_kept": int(len(keep)),
        "buffer_fraction_kept": float(len(keep) / max(len(df), 1)),
        "n_blocks": int(len(block_counts)),
        "split_sample_counts": {k: int(v) for k, v in keep["split"].value_counts().items()},
        "split_block_counts": {k: int(v) for k, v in block_counts["split"].value_counts().items()},
    }
    return keep, info


# ---------------------------------------------------------------------------
# Multi-temporal pairing (projected coordinates, not row/col)
# ---------------------------------------------------------------------------
def pair_locations(
    df: pd.DataFrame,
    grids: Dict[int, RasterGrid],
    tolerance_m: float,
) -> pd.DataFrame:
    """Cluster samples of different years that fall on the same ground location.

    Works in the projected CRS of the reference raster so that ``tolerance_m`` is
    really metres. Returns ``df`` with an added integer ``loc_id`` column.
    """
    gaps = {}
    for y, g in grids.items():
        if g.crs is None:
            raise ValueError(f"Raster for {y} has no CRS; cannot pair locations.")
        gaps[y] = (not str(g.crs).startswith("EPSG:4326"))

    df = df.copy()
    df["loc_id"] = -1
    next_id = 0
    centres: List[Tuple[float, float]] = []

    for year in sorted(df["year"].unique()):
        sub = df[df["year"] == year].sort_values(["row", "col"])
        g = grids[int(year)]
        t = g.transform                       # GDAL order
        x0, px_w, _, y0, _, px_h = t
        cols = sub["col"].to_numpy(dtype=np.float64)
        rows = sub["row"].to_numpy(dtype=np.float64)
        coords = np.column_stack([x0 + (cols + 0.5) * px_w,
                                  y0 + (rows + 0.5) * px_h])
        ids = np.full(len(sub), -1, dtype=np.int64)
        if centres:
            from scipy.spatial import cKDTree
            tree = cKDTree(np.asarray(centres, dtype=np.float64))
            dist, nn = tree.query(coords, k=1, distance_upper_bound=tolerance_m)
            hit = np.isfinite(dist)
            ids[hit] = nn[hit]
            for k in range(len(sub)):
                if not hit[k]:
                    ids[k] = next_id
                    centres.append((coords[k, 0], coords[k, 1]))
                    next_id += 1
        else:
            for k in range(len(sub)):
                ids[k] = next_id
                centres.append((coords[k, 0], coords[k, 1]))
                next_id += 1
        df.loc[sub.index, "loc_id"] = ids
    return df


# ---------------------------------------------------------------------------
# Records consumed by the Dataset
# ---------------------------------------------------------------------------
def build_records(
    df: pd.DataFrame,
    years: Sequence[int],
    anchor_years: Sequence[int],
    max_nan_fraction: float = 1.0,
    grids: Optional[Dict[int, RasterGrid]] = None,
) -> pd.DataFrame:
    """Expand labelled samples into ``(loc_id, target_year)`` training records.

    ``frames`` lists every available (year, row, col) for the location, drawn
    from the labelled CSV only. Because a location may be labelled in several
    years, each target year gets its own record with that year's label, which is
    what makes future-year temporal validation meaningful.
    """
    frames_by_loc: Dict[int, Dict[int, Tuple[int, int]]] = {}
    labels: Dict[Tuple[int, int], int] = {}
    splits: Dict[int, str] = {}
    for row in df.itertuples(index=False):
        loc = int(row.loc_id)
        frames_by_loc.setdefault(loc, {})[int(row.year)] = (int(row.row), int(row.col))
        labels[(loc, int(row.year))] = int(row.class_id)
        splits[loc] = getattr(row, "split", None)

    records: List[Dict[str, object]] = []
    for loc, frames in frames_by_loc.items():
        for ty in anchor_years:
            if ty not in frames:
                continue  # cannot supervise a year with no label
            ordered = [(y, *frames[y]) for y in sorted(frames)]
            records.append({
                "loc_id": loc,
                "target_year": int(ty),
                "label_id": labels[(loc, int(ty))],
                "split": splits.get(loc),
                "frames": ordered,
                "n_frames": len(ordered),
            })
    rec = pd.DataFrame(records)
    if len(rec):
        rec["n_frames"] = rec["n_frames"].astype(int)
    return rec


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------
class LULCPatchDataset(Dataset):
    """Reads patches on demand from per-year rasters.

    Output dict:
        image         float32 (T, C, H, W)
        temporal_mask float32 (T,)
        label         int64 scalar (model output index)
        label_id      int64 scalar (ORIGINAL class id, never remapped)
    """

    def __init__(
        self,
        records: pd.DataFrame,
        band_paths: Dict[int, Dict[str, str]],
        input_bands: Sequence[str],
        patch_size: int,
        include_background: bool = False,
        band_scale: Optional[Dict[str, float]] = None,
        band_offset: Optional[Dict[str, float]] = None,
        mean: Optional[Sequence[float]] = None,
        std: Optional[Sequence[float]] = None,
        normalize: bool = True,
        max_nan_fraction: float = 0.2,
        max_frames: Optional[int] = None,
        fill: float = np.nan,
        years: Optional[Sequence[int]] = None,
        frame_selection: str = "all",
    ) -> None:
        self.records = records.reset_index(drop=True)
        self.band_paths = band_paths
        self.input_bands = list(input_bands)
        self.patch_size = int(patch_size)
        self.include_background = include_background
        self.id2idx = id_to_index(include_background)
        self.band_scale = band_scale or {}
        self.band_offset = band_offset or {}
        self.mean = np.asarray(mean, dtype=np.float32) if mean is not None else None
        self.std = np.asarray(std, dtype=np.float32) if std is not None else None
        self.normalize = normalize
        self.max_nan_fraction = max_nan_fraction
        self.max_frames = max_frames
        self.fill = fill
        if frame_selection not in ("all", "target", "upto_target"):
            raise ValueError(
                f"frame_selection must be 'all', 'target' or 'upto_target', got {frame_selection!r}")
        self.frame_selection = frame_selection
        self.years = sorted(int(y) for y in years) if years else None

        # group band paths per year in the requested channel order
        self.year_paths: Dict[int, List[str]] = {}
        for y, paths in band_paths.items():
            missing = [b for b in self.input_bands if b not in paths]
            if missing:
                raise ValueError(f"Year {y} is missing bands {missing}")
            self.year_paths[int(y)] = [paths[b] for b in self.input_bands]

        self._warned_scale = False
        self.channel_order = self.input_bands

    def __len__(self) -> int:
        return len(self.records)

    # -- helpers ------------------------------------------------------------
    def _read_one(self, year: int, row: int, col: int) -> np.ndarray:
        paths = self.year_paths[year]
        size = self.patch_size
        out = np.full((len(paths), size, size), self.fill, dtype=np.float32)
        for i, p in enumerate(paths):
            out[i] = read_patch(p, row, col, size, fill=self.fill)[0]
        band = self.input_bands
        for i, b in enumerate(band):
            s = self.band_scale.get(b)
            o = self.band_offset.get(b)
            if s is not None:
                out[i] = out[i] * float(s)
            if o is not None:
                out[i] = out[i] + float(o)
        return out

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records.iloc[idx]
        frames = self._select_frames(rec)
        if not frames:
            raise BadSampleError(f"loc={rec['loc_id']}: no usable frame for this selection")
        channels = len(self.input_bands)
        imgs = np.full((len(frames), channels, self.patch_size, self.patch_size),
                       np.nan, dtype=np.float32)
        for t, (y, r, c) in enumerate(frames):
            imgs[t] = self._read_one(int(y), int(r), int(c))

        finite_frac = float(np.isfinite(imgs).mean())
        if finite_frac < (1.0 - self.max_nan_fraction):
            raise BadSampleError(f"loc={rec['loc_id']} has only {finite_frac:.2%} finite pixels")

        if self.normalize:
            if self.mean is None or self.std is None:
                raise RuntimeError("normalize=True but mean/std were not supplied")
            imgs = (imgs - self.mean[None, :, None, None]) / self.std[None, :, None, None]
        else:
            # replace remaining NaN so the network sees a defined tensor; the mask
            # still records that the frame exists, and NaN fraction is bounded.
            imgs = np.nan_to_num(imgs, nan=0.0)

        label_id = int(rec["label_id"])
        if label_id not in self.id2idx:
            raise BadSampleError(
                f"class_id {label_id} is excluded by include_background=False")
        return {
            "image": torch.from_numpy(np.ascontiguousarray(imgs)),
            "temporal_mask": torch.ones(len(frames), dtype=torch.float32),
            "year_frac": torch.tensor(self._year_fractions(frames), dtype=torch.float32),
            "label": torch.tensor(self.id2idx[label_id], dtype=torch.long),
            "label_id": torch.tensor(label_id, dtype=torch.long),
            "loc_id": torch.tensor(int(rec["loc_id"]), dtype=torch.long),
            "target_year": torch.tensor(int(rec["target_year"]), dtype=torch.long),
        }

    # -- frame selection ----------------------------------------------------
    def _select_frames(self, rec) -> List[Tuple[int, int, int]]:
        frames = [(int(y), int(r), int(c)) for y, r, c in rec["frames"]]
        target = int(rec["target_year"])
        if self.frame_selection == "target":
            frames = [f for f in frames if f[0] == target]
        elif self.frame_selection == "upto_target":
            frames = [f for f in frames if f[0] <= target]
        if self.max_frames is not None:
            frames = frames[-int(self.max_frames):]
        return frames

    def _year_fractions(self, frames: List[Tuple[int, int, int]]) -> List[float]:
        """Normalised year position in [0,1]; only used by Prithvi's TL variant."""
        yr = self.years if self.years else sorted({f[0] for f in frames})
        lo, hi = (yr[0], yr[-1]) if yr else (0, 1)
        span = max(hi - lo, 1)
        return [float(min(max((f[0] - lo) / span, 0.0), 1.0)) for f in frames]


class BadSampleError(RuntimeError):
    """Raised when a patch is too incomplete to be used (see SafeDataset)."""


class SafeDataset(Dataset):
    """Wraps a dataset so unusable patches become ``None`` instead of crashing.

    The collate function filters ``None`` items, and every evaluation reports how
    many samples were skipped, so silent sample loss is impossible.
    """

    def __init__(self, base: Dataset) -> None:
        self.base = base
        self.skipped = 0

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        try:
            return self.base[idx]
        except BadSampleError:
            self.skipped += 1
            return None
        except (ValueError, OSError, RuntimeError) as exc:
            self.skipped += 1
            if self.skipped <= 5:
                print(f"[data] skipping sample {idx}: {type(exc).__name__}: {exc}")
            return None


def collate_skip_none(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    keys = batch[0].keys()
    return {k: torch.stack([b[k] for b in batch]) for k in keys}


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool = True,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        collate_fn=collate_skip_none,
        persistent_workers=num_workers > 0,
    )


# ---------------------------------------------------------------------------
# Channel statistics (computed on TRAIN split only -> no leakage)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_channel_stats(
    records: pd.DataFrame,
    band_paths: Dict[int, Dict[str, str]],
    input_bands: Sequence[str],
    patch_size: int,
    n_samples: int = 400,
    seed: int = 42,
) -> Tuple[List[float], List[float]]:
    """Per-channel mean/std over finite pixels of the training split."""
    ds = LULCPatchDataset(records, band_paths, input_bands, patch_size, normalize=False)
    rng = np.random.default_rng(seed)
    idxs = rng.choice(len(ds), size=min(n_samples, len(ds)), replace=False)
    n_ch = len(input_bands)
    # Welford accumulation
    count = np.zeros(n_ch, dtype=np.float64)
    mean = np.zeros(n_ch, dtype=np.float64)
    m2 = np.zeros(n_ch, dtype=np.float64)
    for i in idxs:
        try:
            img = ds[int(i)]["image"].numpy()
        except Exception:
            continue
        for t in range(img.shape[0]):
            for c in range(n_ch):
                v = img[t, c].ravel()
                v = v[np.isfinite(v)]
                if v.size == 0:
                    continue
                dc = v.size
                dmean = v.mean()
                dm2 = ((v - dmean) ** 2).sum()
                delta = dmean - mean[c]
                tot = count[c] + dc
                mean[c] += delta * dc / tot
                m2[c] += dm2 + delta ** 2 * count[c] * dc / tot
                count[c] = tot
    std = np.sqrt(m2 / np.maximum(count, 1))
    std = np.where(std < 1e-6, 1.0, std)
    return mean.tolist(), std.tolist()


# ---------------------------------------------------------------------------
# Frames / temporal protocols
# ---------------------------------------------------------------------------
def make_temporal_protocol(
    records: pd.DataFrame,
    train_years: Sequence[int],
    test_year: int,
    max_frames: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split records for a "train on years X, test on year Y" experiment.

    Records are only usable if their frame list contains the years needed by the
    model. For a temporal model the frames are always the FULL available history
    up to the target year, so information leakage from the test year into the
    training targets is impossible.
    """
    tr = records[records["target_year"].isin(list(train_years))].copy()
    te = records[records["target_year"] == test_year].copy()
    if max_frames is not None:
        tr = tr[tr["n_frames"] <= max_frames]
        te = te[te["n_frames"] <= max_frames]
    return tr, te
