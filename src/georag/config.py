"""Canonical GeoRAG configuration: class codebook, band order, run settings.

PROJECT-OWNER-APPROVED CLASS CONVENTION (from FINAL_DATASET_AUDIT):

    id  name
    --  ----------------------
     0  Background / Unclassified
     1  Water
     2  Urban
     3  Soil
     4  Vegetation

The original numeric ids are NEVER remapped. The four supervised LULC classes
are trained as a 4-way problem with the internal index

    internal_index = class_id - 1        (1 -> 0, 2 -> 1, 3 -> 2, 4 -> 3)

and every prediction is converted back to the original id before it is written
to disk. Class 0 is excluded from supervised training by default because it
means "not labelled", not "a land-cover type"; pass ``include_background=True``
to keep it as a fifth class.

The thematic meaning of these labels is the project owner's approved working
convention. It has NOT been independently validated against field/ground-truth
data, and nothing in this project claims otherwise.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

# ----------------------------------------------------------------------------
# Class codebook (approved working convention - do not edit without the audit)
# ----------------------------------------------------------------------------
CLASS_MAP: Dict[int, str] = {
    0: "Background",
    1: "Water",
    2: "Urban",
    3: "Soil",
    4: "Vegetation",
}

LULC_CLASS_IDS: List[int] = [1, 2, 3, 4]

# Diverging, colour-blind-safe palette keyed by ORIGINAL class id.
CLASS_COLORS: Dict[int, str] = {
    0: "#9e9e9e",
    1: "#1f77b4",   # Water
    2: "#d62728",   # Urban
    3: "#bcbd22",   # Soil
    4: "#2ca02c",   # Vegetation
}


def n_classes(include_background: bool = False) -> int:
    return 5 if include_background else 4


def supervised_ids(include_background: bool = False) -> List[int]:
    return [0, 1, 2, 3, 4] if include_background else list(LULC_CLASS_IDS)


def id_to_index(include_background: bool = False) -> Dict[int, int]:
    """Original class_id -> model output index."""
    return {cid: i for i, cid in enumerate(supervised_ids(include_background))}


def index_to_id(include_background: bool = False) -> Dict[int, int]:
    """Model output index -> original class_id."""
    return {i: cid for cid, i in id_to_index(include_background).items()}


def index_to_name(include_background: bool = False) -> Dict[int, str]:
    return {i: CLASS_MAP[cid] for i, cid in index_to_id(include_background).items()}


# ----------------------------------------------------------------------------
# Band order
# ----------------------------------------------------------------------------
# The Landsat stacks hold, per the audit: Blue, Green, Red, NIR, SWIR1, SWIR2,
# Thermal. The index rasters hold NDVI, NDBI, NDWI.
SPECTRAL_BANDS: List[str] = ["blue", "green", "red", "nir", "swir1", "swir2", "thermal"]
INDEX_BANDS: List[str] = ["ndvi", "ndbi", "ndwi"]

# Prithvi-EO 2.0 pretraining band order (HLS v2, verified against the official
# model card: Blue, Green, Red, Narrow NIR, SWIR 1, SWIR 2).
PRITHVI_BANDS: List[str] = ["blue", "green", "red", "nir", "swir1", "swir2"]

# Prithvi-EO 2.0 per-band normalisation published with the official weights.
PRITHVI_MEAN: List[float] = [1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0]
PRITHVI_STD: List[float] = [2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0]
PRITHVI_NODATA_FILL: float = 0.0001


# ----------------------------------------------------------------------------
# Run configuration
# ----------------------------------------------------------------------------
@dataclass
class RunConfig:
    """Everything a training/eval run needs, serialisable to JSON."""

    # --- input -----------------------------------------------------------------
    years: List[int] = field(default_factory=lambda: [2015, 2020, 2025])
    samples_csv: Optional[str] = None
    raster_manifest: Optional[str] = None       # year -> band/index -> path
    patch_cache_dir: Optional[str] = None

    # --- patch / model input ---------------------------------------------------
    patch_size: int = 224
    input_bands: List[str] = field(default_factory=lambda: list(SPECTRAL_BANDS) + list(INDEX_BANDS))
    include_background: bool = False
    temporal_frames: int = 3                    # how many years the model consumes
    anchor_year: int = 2015

    # --- data hygiene ----------------------------------------------------------
    nodata_as_nan: bool = True
    max_nan_fraction: float = 0.20              # whole-patch reject threshold
    # Per-band multiplicative/additive conversion applied BEFORE normalisation.
    # The audit says provenance of calibration is incomplete, so nothing is
    # applied unless you state it here. Landsat C2 L2 surface reflectance, for
    # example, needs band_scale ~0.0000275 and band_offset ~-0.2, or a simple
    # 0.0001 if your rasters are DN already divided by 10000.
    band_scale: Optional[Dict[str, float]] = None
    band_offset: Optional[Dict[str, float]] = None
    index_scale: Optional[Dict[str, float]] = None  # e.g. {"ndvi": 0.0001}
    index_offset: Optional[Dict[str, float]] = None
    # Values assumed to be in reflectance x 10000 units already (needed by Prithvi).
    reflectance_x10000: bool = False
    spatial_block_multiplier: int = 2           # block = patch_size * this
    coordinate_match_tolerance_px: float = 1.0  # CSV row/col vs geotransform
    multitemporal_match_m: float = 30.0         # cross-year pairing tolerance

    # --- split -----------------------------------------------------------------
    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15
    split_seed: int = 42

    # --- optimisation ----------------------------------------------------------
    seed: int = 42
    epochs: int = 30
    batch_size: int = 16
    num_workers: int = 4
    lr: float = 3e-4
    weight_decay: float = 0.05
    warmup_epochs: int = 2
    scheduler: str = "cosine"
    label_smoothing: float = 0.05
    class_weighted_loss: bool = True
    grad_clip: float = 1.0
    amp: bool = True
    patience: int = 8

    # --- inference -------------------------------------------------------------
    inference_stride: int = 112
    batch_size_infer: int = 32

    def to_json(self, path: Path | str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=2)

    @classmethod
    def from_json(cls, path: Path | str) -> "RunConfig":
        with open(path, "r", encoding="utf-8") as fh:
            raw: Dict[str, Any] = json.load(fh)
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown keys in {path}: {sorted(unknown)}")
        return cls(**raw)

    def validate(self) -> List[str]:
        """Return a list of fatal configuration problems (empty == OK)."""
        errs: List[str] = []
        if self.patch_size % 32 != 0:
            errs.append(
                f"patch_size={self.patch_size} must be a multiple of 32 for the "
                "Swin/Prithvi patch grids (checkpoints are also trained at 224)."
            )
        if abs(self.train_frac + self.val_frac + self.test_frac - 1.0) > 1e-6:
            errs.append("train_frac + val_frac + test_frac must equal 1.0")
        if self.temporal_frames < 1:
            errs.append("temporal_frames must be >= 1")
        if self.temporal_frames > len(self.years):
            errs.append("temporal_frames cannot exceed the number of years")
        if self.anchor_year not in self.years:
            errs.append(f"anchor_year {self.anchor_year} not in years {self.years}")
        if not self.input_bands:
            errs.append("input_bands is empty")
        bad = [b for b in self.input_bands
               if b not in SPECTRAL_BANDS + INDEX_BANDS]
        if bad:
            errs.append(f"unknown bands in input_bands: {bad}")
        return errs
