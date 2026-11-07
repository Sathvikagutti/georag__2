#!/usr/bin/env python
"""PHASE 2 / PHASE 3 - verify the dataset and decide the input schema per model.

Does exactly four things and never edits an input file:

1. Reads the sample CSV and audits it (columns, classes, years, feature values).
2. Discovers (or loads) the raster manifest: which GeoTIFF is which band/year.
3. Verifies raster availability, CRS/transform/size alignment, dtype, nodata and
   the measured value range of every band.
4. Validates the GPU/grid link: are the CSV ``row``/``col`` indices actually
   consistent with the CSV ``longitude``/``latitude`` under the raster's
   geotransform? A mismatch means the labels and the imagery are not on the same
   grid, and training would be silently wrong.

Outputs (all under results/dataset/):
    run_config.json        settings consumed by every training script
    samples_audit.json     the measured sample audit
    raster_manifest.json   only written with --autodetect (a PROPOSAL to confirm)

Usage
-----
    # 1. point it at the folder holding your Landsat/index GeoTIFFs
    python src/prepare_training_data.py --autodetect --data-root "D:/GeoRAG/rasters"

    # 2. or validate a manifest you wrote/edited by hand
    python src/prepare_training_data.py --manifest configs/raster_manifest.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from georag.config import (
    CLASS_MAP,
    INDEX_BANDS,
    RunConfig,
    SPECTRAL_BANDS,
)
from georag.data import audit_samples, load_samples
from georag.geo import (
    compare_grids,
    autodetect_manifest,
    load_manifest,
    lonlat_to_rowcol,
    read_grid_meta,
    resolve_band_paths,
)
from georag.index_store import (
    RASTER_MANIFEST,
    RUN_CONFIG,
    SAMPLES_AUDIT,
    save_json,
)
from georag.paths import CONFIGS_DIR, PROJECT_ROOT, bootstrap_import_path, ensure_dirs, rel

bootstrap_import_path()

CSV_NAME = "Training_Samples_Vijayawada_AOI.csv"


def find_csv(explicit: Optional[str]) -> Optional[Path]:
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    for p in PROJECT_ROOT.rglob(CSV_NAME):
        if p.is_file():
            return p
    return None


def measure_band_values(path: str, band: int = 1, window: int = 256) -> Dict[str, object]:
    """Read a small central window and report real value statistics."""
    import rasterio
    with rasterio.open(path) as ds:
        r0 = max(ds.height // 2 - window // 2, 0)
        c0 = max(ds.width // 2 - window // 2, 0)
        from rasterio.windows import Window
        win = Window(c0, r0, min(window, ds.width), min(window, ds.height))
        arr = ds.read(1, window=win).astype(np.float64)
        nodata = ds.nodata
        if nodata is not None:
            arr[arr == nodata] = np.nan
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return {"path": path, "finite_pixels": 0}
        return {
            "path": path,
            "band_description": (ds.descriptions[0] if ds.descriptions else None),
            "dtype": ds.dtypes[0],
            "nodata": nodata,
            "finite_pixels": int(finite.size),
            "nan_fraction": float(1 - finite.size / arr.size),
            "min": float(finite.min()),
            "median": float(np.median(finite)),
            "p95": float(np.percentile(finite, 95)),
            "max": float(finite.max()),
        }


def infer_unit(stats: Dict[str, object]) -> str:
    med = stats.get("median")
    if med is None:
        return "unknown"
    if -1.5 < med < 1.5:
        return "reflectance 0..1"
    if 1.5 <= med < 200:
        return "ambiguous (0..255-like or scaled index)"
    if 200 <= med <= 20000:
        return "reflectance x10000 (Landsat/HLS SR scaling)"
    return "ambiguous / out of typical range"


def georef_check(path: str, df, tol_px: float, n: int = 2000, seed: int = 0):
    """Compare CSV (row,col) against (row,col) derived from (longitude,latitude)."""
    grid = read_grid_meta(path)
    if grid.crs is None:
        return {"ok": False, "reason": "raster has no CRS"}
    sub = df.sample(n=min(n, len(df)), random_state=seed)
    preds = []
    keep = []
    for r in sub.itertuples(index=False):
        try:
            pr, pc = lonlat_to_rowcol(grid, float(r.longitude), float(r.latitude))
        except Exception:
            continue
        preds.append((pr, pc))
        keep.append((float(r.row), float(r.col)))
    if not preds:
        return {"ok": False, "reason": "no samples could be transformed"}
    preds = np.asarray(preds)
    keep = np.asarray(keep)
    d = np.sqrt(((preds - keep) ** 2).sum(axis=1))
    within = float((d <= tol_px).mean())
    return {
        "ok": within >= 0.95,
        "n_checked": int(len(d)),
        "median_error_px": float(np.median(d)),
        "p95_error_px": float(np.percentile(d, 95)),
        "fraction_within_tolerance": within,
        "tolerance_px": tol_px,
        "row_range": [int(keep[:, 0].min()), int(keep[:, 0].max())],
        "col_range": [int(keep[:, 1].min()), int(keep[:, 1].max())],
        "raster_height": grid.height,
        "raster_width": grid.width,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", default=None, help=f"path to {CSV_NAME}")
    ap.add_argument("--data-root", default=None,
                    help="folder containing the GeoTIFFs (searched recursively)")
    ap.add_argument("--autodetect", action="store_true",
                    help="propose a manifest from filenames (must be confirmed)")
    ap.add_argument("--manifest", default=None, help="existing manifest JSON to validate")
    ap.add_argument("--years", nargs="*", type=int, default=[2015, 2020, 2025])
    ap.add_argument("--bands", nargs="*", default=SPECTRAL_BANDS + INDEX_BANDS,
                    help="channels to require for every year")
    ap.add_argument("--background", action="store_true",
                    help="train class 0 as a fifth class (default: excluded)")
    ap.add_argument("--anchor-year", type=int, default=2015)
    ap.add_argument("--patch-size", type=int, default=224)
    ap.add_argument("--tol-px", type=float, default=1.0,
                    help="tolerance for the row/col vs lon/lat check")
    ap.add_argument("--write-config", action="store_true", default=True)
    args = ap.parse_args()

    ensure_dirs()
    problems: List[str] = []
    warnings: List[str] = []

    # ---------------- 1. samples -------------------------------------------
    csv_path = find_csv(args.samples)
    if csv_path is None:
        print(f"[FAIL] {CSV_NAME} not found. Pass --samples <path>.")
        return 2
    print(f"[samples] {rel(csv_path)}")
    df = load_samples(csv_path)
    audit = audit_samples(df)
    print(f"[samples] rows={audit['n_rows']:,}  years={sorted(audit['by_year'])}  "
          f"classes={sorted(audit['by_class'])}")
    for y, d in audit["class_by_year"].items():
        total = sum(d.values())
        print(f"   {y}: " + ", ".join(f"{CLASS_MAP.get(c, c)}={v:,} ({v/total:.1%})"
                                      for c, v in sorted(d.items())))
    if audit["unknown_class_ids"]:
        problems.append(f"class ids outside the approved codebook: {audit['unknown_class_ids']}")
    if audit["class_name_conflicts"]:
        warnings.append(f"class_id/class_name inconsistencies: {audit['class_name_conflicts']}")
    for b, s in audit["feature_stats"].items():
        if s["constant"]:
            problems.append(f"{b} is constant in the CSV")
    save_json(audit, SAMPLES_AUDIT)

    # ---------------- 2. raster manifest -----------------------------------
    manifest: Optional[Dict[str, object]] = None
    if args.manifest:
        manifest = load_manifest(args.manifest)
        print(f"[manifest] loaded {rel(args.manifest)}")
        # persist a canonical copy so every downstream step finds it at the
        # documented default path
        save_json(manifest, RASTER_MANIFEST)
        print(f"[manifest] copied to {rel(RASTER_MANIFEST)}")
    if args.autodetect:
        if not args.data_root:
            print("[FAIL] --autodetect needs --data-root")
            return 2
        proposal = autodetect_manifest(args.data_root, args.years)
        RASTER_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        save_json(proposal, RASTER_MANIFEST)
        print(f"[manifest] PROPOSAL written to {rel(RASTER_MANIFEST)} "
              "(filename-derived; confirm every path before training)")
        for y in args.years:
            bands = proposal["bands"][str(y)]
            if not bands:
                problems.append(f"no rasters detected for {y}")
            print(f"   {y}: " + ", ".join(sorted(bands)) if bands else f"   {y}: nothing found")
        if proposal["unmatched_files"]:
            print(f"[manifest] {len(proposal['unmatched_files'])} files could not be "
                  "matched to a year+band (first 10):")
            for f in proposal["unmatched_files"][:10]:
                print("   -", rel(f))
        manifest = proposal

    band_stats: Dict[str, Dict[str, object]] = {}
    if manifest is None:
        if RASTER_MANIFEST.exists():
            manifest = load_manifest(RASTER_MANIFEST)
            print(f"[manifest] reusing {rel(RASTER_MANIFEST)}")
        else:
            print("[manifest] none available. Re-run with --autodetect --data-root <folder> "
                  "or --manifest <file>. Raster checks skipped.")
            save_json({"years": args.years, "bands": {}, "note": "no rasters validated"},
                      RASTER_MANIFEST)

    grids_by_year: Dict[int, Dict[str, object]] = {}
    for y in args.years:
        paths, missing = resolve_band_paths(manifest, y, args.bands)
        if missing:
            problems.append(f"{y}: missing band rasters {missing}")
        if not paths:
            continue
        grids = {b: read_grid_meta(p) for b, p in paths.items()}
        issues = compare_grids(grids)
        if issues:
            problems.extend([f"{y}: {i}" for i in issues])
        else:
            ref = next(iter(grids.values()))
            print(f"[grid] {y}: {ref.height}x{ref.width} crs={ref.crs} "
                  f"px={ref.pixel_size:.3f} bands={len(grids)} alignment OK")
        grids_by_year[y] = {b: g.as_dict() for b, g in grids.items()}

        for b, p in paths.items():
            st = measure_band_values(p)
            st["unit_guess"] = infer_unit(st)
            band_stats[f"{y}/{b}"] = st

        note = ""
        refcrs = next(iter(grids.values())).crs
        if not next(iter(grids.values())).crs_is_projected():
            warnings.append(f"{y}: CRS {refcrs} is geographic; area calculations "
                            "will use a geodesic pixel area, not a projected one")
        if not note:
            print(f"   dtype={next(iter(grids.values())).dtype} "
                  f"nodata={next(iter(grids.values())).nodata}")

    if grids_by_year:
        print("\n[values] measured reflectance/index ranges (central 256x256 window):")
        for key, st in sorted(band_stats.items()):
            if "median" not in st:
                continue
            print(f"   {key:<16} min={st['min']:>10.4f} median={st['median']:>10.4f} "
                  f"p95={st['p95']:>10.4f} max={st['max']:>10.4f}  -> {st['unit_guess']}")

        # reflectance channels must share one unit; thermal is a temperature in
        # kelvin and is excluded from this comparison on purpose
        refl_bands = [b for b in SPECTRAL_BANDS if b != "thermal"]
        units = {st.get("unit_guess") for k, st in band_stats.items()
                 if k.split("/")[1] in refl_bands}
        if len(units) > 1:
            warnings.append(f"reflectance bands are not in one consistent unit: {sorted(units)}")
        thermal = [st for k, st in band_stats.items() if k.endswith("/thermal")]
        if thermal and thermal[0].get("median", 0) > 100:
            print(f"[units] thermal median {thermal[0]['median']:.1f} -> looks like kelvin, "
                  "not reflectance. It is a channel only if you add it consciously.")

    # ---------------- 3. georeferencing check ------------------------------
    georef: Dict[str, object] = {}
    for y in args.years:
        sub = df[df["year"] == y]
        if sub.empty:
            continue
        if not manifest:
            continue
        red_paths, _ = resolve_band_paths(manifest, y, ["red"])
        ref = red_paths.get("red")
        if ref is None:
            any_paths, _ = resolve_band_paths(manifest, y, args.bands)
            ref = next(iter(any_paths.values()), None)
        if not ref:
            continue
        res = georef_check(ref, sub, args.tol_px)
        georef[str(y)] = res
        status = "OK" if res.get("ok") else "FAIL"
        print(f"[georef] {y}: {status} median error "
              f"{res.get('median_error_px', float('nan')):.2f} px, "
              f"{res.get('fraction_within_tolerance', 0):.1%} within {args.tol_px} px")
        if not res.get("ok"):
            problems.append(
                f"{y}: CSV row/col disagree with longitude/latitude under the raster "
                f"geotransform (median error {res.get('median_error_px'):.2f} px). "
                "The labels and the imagery are on different grids; do not train yet."
            )

    # ---------------- 4. config -------------------------------------------
    cfg = RunConfig(
        years=list(args.years),
        samples_csv=str(csv_path),
        raster_manifest=str(RASTER_MANIFEST),
        patch_size=args.patch_size,
        input_bands=list(args.bands),
        include_background=bool(args.background),
        anchor_year=args.anchor_year,
        coordinate_match_tolerance_px=args.tol_px,
    )
    cfg.to_json(RUN_CONFIG)
    # keep the canonical config where humans expect it too
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    cfg.to_json(CONFIGS_DIR / "georag.json")
    print(f"\n[config] written to {rel(RUN_CONFIG)} and configs/georag.json")

    report = {
        "samples_csv": str(csv_path),
        "sample_audit": audit,
        "raster_grids": grids_by_year,
        "band_value_stats": band_stats,
        "georef_check": georef,
        "problems": problems,
        "warnings": warnings,
        "ready_for_patch_extraction": not problems,
    }
    save_json(report, Path("results/dataset/prepare_report.json"))

    print("\n" + "=" * 78)
    if problems:
        print("BLOCKING PROBLEMS (fix before training):")
        for p in problems:
            print("  -", p)
    else:
        print("No blocking problems found.")
    if warnings:
        print("\nWARNINGS (scientific validity, not blockers):")
        for w in warnings:
            print("  -", w)
    print("=" * 78)
    print("\nNext: python src/prepare_image_patches.py")
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
