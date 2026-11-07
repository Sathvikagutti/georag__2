"""Persist and load the patch index (records) as JSONL.

JSONL is used instead of CSV because each record carries a variable-length list
of ``(year, row, col)`` frames.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

from .paths import RESULTS_DIR

DATASET_DIR = RESULTS_DIR / "dataset"
PATCH_INDEX_JSONL = DATASET_DIR / "patch_index.jsonl"
PATCH_INDEX_SUMMARY = DATASET_DIR / "patch_index_summary.json"
RASTER_MANIFEST = DATASET_DIR / "raster_manifest.json"
SAMPLES_AUDIT = DATASET_DIR / "samples_audit.json"
RUN_CONFIG = DATASET_DIR / "run_config.json"


def save_records(records: pd.DataFrame, path: Path | str) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for row in records.to_dict(orient="records"):
            frames = [[int(y), int(r), int(c)] for y, r, c in row["frames"]]
            out = {
                "loc_id": int(row["loc_id"]),
                "target_year": int(row["target_year"]),
                "label_id": int(row["label_id"]),
                "split": row.get("split"),
                "frames": frames,
            }
            fh.write(json.dumps(out) + "\n")
            n += 1
    return n


def load_records(path: Path | str) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Patch index not found: {path}\n"
            "Run: python src/prepare_image_patches.py --config configs/georag.json"
        )
    rows: List[Dict[str, object]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            r["frames"] = [tuple(f) for f in r["frames"]]
            r["n_frames"] = len(r["frames"])
            rows.append(r)
    if not rows:
        raise ValueError(f"{path} is empty; re-run prepare_image_patches.py")
    return pd.DataFrame(rows)


def save_json(obj: Dict[str, object], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=str)


def load_json(path: Path | str) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)
