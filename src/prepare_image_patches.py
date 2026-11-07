#!/usr/bin/env python
"""PHASE 4 - build the patch index: spatial splits, temporal pairing, records.

Creates ``results/dataset/patch_index.jsonl``: one line per (location, target
year) with the list of available ``(year, row, col)`` frames. No raster is
modified, no image is written to disk (patches are read on demand during
training), and no label is changed.

What it guarantees
------------------
* One physical location belongs to exactly ONE split (train/val/test). Split
  assignment happens on 2-D spatial blocks in the reference raster's projected
  grid, and any patch whose 224x224 window would cross a block edge is dropped.
* Cross-year identity is resolved in metres via ``--match-m``, because the three
  rasters have different shapes/origins, so equal row/col means different ground.
* Class 0 samples are excluded from supervision unless ``--background``.

Usage
-----
    python src/prepare_image_patches.py
    python src/prepare_image_patches.py --config configs/georag.json --match-m 30
    python src/prepare_image_patches.py --dump-patches 16   # also save a preview
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from georag.config import CLASS_MAP, RunConfig, id_to_index, supervised_ids
from georag.data import assign_spatial_splits, audit_samples, build_records, load_samples, pair_locations
from georag.geo import projected_xy, read_grid_meta, resolve_band_paths
from georag.index_store import (
    PATCH_INDEX_JSONL,
    PATCH_INDEX_SUMMARY,
    RASTER_MANIFEST,
    load_json,
    save_json,
    save_records,
)
from georag.paths import CONFIGS_DIR, PROJECT_ROOT, bootstrap_import_path, ensure_dirs, rel

bootstrap_import_path()


def block_assign_at_location_level(
    df: pd.DataFrame,
    grids: Dict[int, object],
    ref_year: int,
    patch_size: int,
    block_mult: int,
    fracs: Tuple[float, float, float],
    seed: int,
):
    """Assign splits per LOCATION (not per row) and propagate to every member.

    The row/col of a location differ between years, so block coordinates are
    computed in the projected CRS of ``ref_year``'s raster and converted back to
    that raster's pixel index. This makes the split independent of which year's
    grid a sample came from.
    """
    ref = grids[ref_year]
    t = ref.transform
    x0, px_w, _, y0, _, px_h = t

    loc_rows: List[Dict[str, object]] = []
    for loc_id, grp in df.groupby("loc_id"):
        xs, ys = [], []
        for r in grp.itertuples(index=False):
            g = grids[int(r.year)]
            x, y = projected_xy(g, r.row, r.col)
            xs.append(x)
            ys.append(y)
        cx, cy = float(np.mean(xs)), float(np.mean(ys))
        loc_rows.append({
            "loc_id": int(loc_id),
            "row": int(round((cy - y0) / px_h)),
            "col": int(round((cx - x0) / px_w)),
        })
    loc_df = pd.DataFrame(loc_rows)

    in_bounds = (
        (loc_df["row"] >= patch_size) & (loc_df["row"] < ref.height - patch_size) &
        (loc_df["col"] >= patch_size) & (loc_df["col"] < ref.width - patch_size)
    )
    dropped_out = int((~in_bounds).sum())
    loc_df = loc_df[in_bounds].reset_index(drop=True)

    assigned, info = assign_spatial_splits(loc_df, patch_size, block_mult, fracs, seed)
    info["locations_dropped_outside_reference_raster"] = dropped_out
    split_map = dict(zip(assigned["loc_id"], assigned["split"]))
    df = df.copy()
    df["split"] = df["loc_id"].map(split_map)
    df = df[df["split"].notna()].copy()
    return df, info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(CONFIGS_DIR / "georag.json"))
    ap.add_argument("--samples", default=None)
    ap.add_argument("--match-m", type=float, default=None,
                    help="cross-year pairing tolerance in metres (default: from config)")
    ap.add_argument("--background", action="store_true", help="keep class 0 as a class")
    ap.add_argument("--dump-patches", type=int, default=0,
                    help="also save N sample patches to results/dataset/sample_patches.npz")
    args = ap.parse_args()

    ensure_dirs()
    cfg_path = Path(args.config)
    if not cfg_path.exists():
        raise SystemExit(
            f"{cfg_path} not found. Run first:\n"
            "  python src/prepare_training_data.py --autodetect --data-root <folder>")
    cfg = RunConfig.from_json(cfg_path)
    if args.match_m is not None:
        cfg.multitemporal_match_m = args.match_m
    if args.background:
        cfg.include_background = True

    csv_path = args.samples or cfg.samples_csv
    if not csv_path or not Path(csv_path).exists():
        cand = list(PROJECT_ROOT.rglob("Training_Samples_Vijayawada_AOI.csv"))
        if not cand:
            raise SystemExit("Sample CSV not found. Pass --samples <path>.")
        csv_path = str(cand[0])
    print(f"[samples] {rel(csv_path)}")
    df = load_samples(csv_path)

    manifest_path = Path(cfg.raster_manifest or RASTER_MANIFEST)
    if not manifest_path.exists():
        raise SystemExit(f"Raster manifest missing: {manifest_path}. "
                         "Run prepare_training_data.py first.")
    manifest = load_json(manifest_path)

    # reference grid: the anchor year, used only for split blocking
    ref_year = cfg.anchor_year if cfg.anchor_year in cfg.years else cfg.years[0]
    ref_paths = resolve_band_paths(manifest, ref_year, ["red"])[0]
    ref_path = ref_paths.get("red") or next(iter(resolve_band_paths(manifest, ref_year, cfg.input_bands)[0].values()))
    ref_grid = read_grid_meta(ref_path)
    print(f"[ref] {ref_year} grid {ref_grid.height}x{ref_grid.width} crs={ref_grid.crs} "
          f"px={ref_grid.pixel_size:.3f}")

    grids = {}
    for y in cfg.years:
        paths, missing = resolve_band_paths(manifest, y, cfg.input_bands)
        if missing:
            raise SystemExit(f"{y}: missing bands {missing}; fix the manifest.")
        grids[y] = read_grid_meta(next(iter(paths.values())))
    if not ref_grid.crs_is_projected():
        print("[WARN] reference CRS is not projected; the pairing tolerance in metres "
              "is converted from degrees implicitly and may be imprecise.")

    # ---- 1. cross-year pairing in metres ---------------------------------
    print(f"\n[pair] matching samples across years within {cfg.multitemporal_match_m} m")
    df = pair_locations(df, grids, cfg.multitemporal_match_m)
    per_year_loc = df.groupby("year")["loc_id"].nunique().to_dict()
    print(f"[pair] unique locations per year: {per_year_loc}")
    multi = df.groupby("loc_id")["year"].nunique()
    print(f"[pair] locations present in 1/2/3 years: "
          f"{(multi == 1).sum():,} / {(multi == 2).sum():,} / {(multi == 3).sum():,}")

    # a location that is labelled in several years is legitimate LULC change,
    # but if the label CONFLICTS within one loc-year there is a real problem
    dup = df.duplicated(subset=["loc_id", "year"]).sum()
    if dup:
        print(f"[pair] {dup} duplicate (loc_id, year) rows; keeping the first")
        df = df.drop_duplicates(subset=["loc_id", "year"], keep="first")

    # ---- 2. split assignment at location level ---------------------------
    print(f"\n[split] spatial blocks of {cfg.patch_size * cfg.spatial_block_multiplier} px "
          f"(patch {cfg.patch_size} px + half-patch buffer)")
    df, split_info = block_assign_at_location_level(
        df, grids, ref_year, cfg.patch_size, cfg.spatial_block_multiplier,
        (cfg.train_frac, cfg.val_frac, cfg.test_frac), cfg.split_seed,
    )
    print(f"[split] buffer kept {split_info['buffer_fraction_kept']:.1%} of locations, "
          f"dropped {split_info['buffer_pixels_dropped']:,} straddling a block edge")
    print(f"[split] locations: {split_info['split_sample_counts']}")

    # ---- 3. class filter + records ---------------------------------------
    allowed = supervised_ids(cfg.include_background)
    before = len(df)
    df = df[df["class_id"].isin(allowed)].copy()
    print(f"\n[class] kept ids {allowed}: {len(df):,} / {before:,} rows "
          f"({before - len(df):,} class-0/other rows excluded)")

    anchor_years = list(cfg.years)
    records = build_records(df, cfg.years, anchor_years)
    if records.empty:
        raise SystemExit("No records built. Check class ids and years.")
    print(f"[records] {len(records):,} (location, target_year) records")

    n_written = save_records(records, PATCH_INDEX_JSONL)
    print(f"[write] {rel(PATCH_INDEX_JSONL)} ({n_written:,} records)")

    # ---- 4. summary ------------------------------------------------------
    summary = {
        "config": {
            "years": cfg.years, "patch_size": cfg.patch_size,
            "input_bands": cfg.input_bands, "include_background": cfg.include_background,
            "match_m": cfg.multitemporal_match_m,
            "block_px": cfg.patch_size * cfg.spatial_block_multiplier,
        },
        "samples": audit_samples(df),
        "locations_per_year": {int(k): int(v) for k, v in per_year_loc.items()},
        "locations_by_n_years": {
            "1": int((multi == 1).sum()), "2": int((multi == 2).sum()),
            "3": int((multi == 3).sum()),
        },
        "split": split_info,
        "records": {
            "total": int(len(records)),
            "by_target_year": {int(k): int(v) for k, v in records["target_year"].value_counts().items()},
            "by_split": {str(k): int(v) for k, v in records["split"].value_counts().items()},
            "by_class": {int(k): int(v) for k, v in records["label_id"].value_counts().items()},
            "table_year_x_split": pd.crosstab(records["target_year"], records["split"]).to_dict(),
            "table_year_x_class": pd.crosstab(records["target_year"], records["label_id"]).to_dict(),
        },
        "class_names": {int(c): CLASS_MAP[int(c)] for c in CLASS_MAP},
        "index_mapping": {int(k): int(v) for k, v in id_to_index(cfg.include_background).items()},
        "caveats": [
            "Labels are the project-owner-approved working convention; they have not "
            "been independently verified against ground truth.",
            "Class 0 (Background/Unclassified) is excluded from supervision."
            if not cfg.include_background else "Class 0 kept as a fifth class.",
            "Temporal validation reuses locations across years by design; it is not a "
            "spatially independent test and must be reported separately.",
        ],
    }
    save_json(summary, PATCH_INDEX_SUMMARY)

    print("\n[records] target_year x split")
    print(pd.crosstab(records["target_year"], records["split"]).to_string())
    print("\n[records] target_year x class")
    tab = pd.crosstab(records["target_year"], records["label_id"])
    tab.columns = [f"{c}:{CLASS_MAP[int(c)]}" for c in tab.columns]
    print(tab.to_string())

    # ---- 5. optional patch preview ---------------------------------------
    if args.dump_patches > 0:
        from georag.data import LULCPatchDataset
        band_paths = {}
        for y in cfg.years:
            paths, _ = resolve_band_paths(manifest, y, cfg.input_bands)
            band_paths[y] = paths
        ds = LULCPatchDataset(records, band_paths, cfg.input_bands, cfg.patch_size,
                             include_background=cfg.include_background,
                             normalize=False, frame_selection="upto_target",
                             max_frames=cfg.temporal_frames, years=cfg.years)
        rng = np.random.default_rng(cfg.seed)
        idx = rng.choice(len(ds), size=min(args.dump_patches, len(ds)), replace=False)
        arrays, labels = [], []
        for i in idx:
            try:
                s = ds[int(i)]
            except Exception as exc:
                print(f"   skip {i}: {exc}")
                continue
            arrays.append(s["image"].numpy())
            labels.append(int(s["label_id"]))
        if arrays:
            out = Path("results/dataset/sample_patches.npz")
            np.savez_compressed(out, images=np.stack(arrays), labels=np.array(labels),
                                bands=np.array(cfg.input_bands))
            print(f"[preview] {len(arrays)} patches -> {rel(out)}  "
                  f"shape={np.stack(arrays).shape}")

    print("\nNext: python src/train_swin.py --smoke-test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
