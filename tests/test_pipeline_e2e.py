#!/usr/bin/env python
"""End-to-end verification on SYNTHETIC data.

This does not touch your dataset. It fabricates three tiny multi-band GeoTIFF
stacks plus a CSV in the exact schema of Training_Samples_Vijayawada_AOI.csv,
then runs the real pipeline end to end:

    prepare_training_data -> prepare_image_patches -> train_swin (1 epoch)
    -> evaluate_models -> predict_lulc -> temporal_change_analysis
    -> compare_models

Purpose: prove that the data layer, the raster/CSV validation, the spatial
blocking, the patch reader, the trainer, the metrics, the map writer and the
change analysis all execute and produce files. The synthetic numbers are
meaningless by construction; only the plumbing is being tested.

    python tests/test_pipeline_e2e.py            # full run
    python tests/test_pipeline_e2e.py --keep     # keep the temp workspace
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / "tests" / "_tmp_e2e"
YEARS = [2015, 2020, 2025]
BANDS = ["blue", "green", "red", "nir", "swir1", "swir2", "thermal"]
INDICES = ["ndvi", "ndbi", "ndwi"]
H = W = 768
PX = 30.0
CRS = "EPSG:32644"          # UTM 44N - Vijayawada
X0, Y0 = 700000.0, 1840000.0
PATCH = 96


def make_rasters() -> None:
    import rasterio
    from rasterio.transform import from_origin

    (TMP / "rasters").mkdir(parents=True, exist_ok=True)
    transform = from_origin(X0, Y0, PX, PX)
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:H, 0:W]

    for i, year in enumerate(YEARS):
        # a smooth synthetic scene: three blobs that grow with the year
        urban = (((xx - 300 - 40 * i) / 150) ** 2 + ((yy - 400) / 120) ** 2) < 1
        water = (((xx - 550) / 110) ** 2 + ((yy - 200) / 90) ** 2) < 1
        veg = (((xx - 200) / 220) ** 2 + ((yy - 250) / 180) ** 2) < 1
        base = 0.10 + 0.05 * np.sin(xx / 60.0) * np.cos(yy / 70.0)
        bands = {
            "blue": base * 0.9, "green": base, "red": base * 1.1,
            "nir": np.where(veg, 0.42, 0.22),
            "swir1": np.where(urban, 0.30, 0.14),
            "swir2": np.where(urban, 0.22, 0.09),
            "thermal": np.full((H, W), 295.0 + 8 * i),
        }
        for b in BANDS:
            arr = np.asarray(bands[b], dtype=np.float32) + rng.normal(0, 0.004, (H, W))
            if b == "thermal":
                arr = np.clip(arr, 250, 330)
            else:
                arr = np.clip(arr, 0.001, 0.99)
            path = TMP / "rasters" / f"{year}_{b}.tif"
            with rasterio.open(path, "w", driver="GTiff", height=H, width=W, count=1,
                               dtype="float32", crs=CRS, transform=transform,
                               nodata=-9999.0, compress="lzw") as dst:
                dst.write(arr.astype(np.float32), 1)

        nir = np.clip(bands["nir"] + rng.normal(0, 0.004, (H, W)), 0.001, 0.99)
        red = np.clip(bands["red"] + rng.normal(0, 0.004, (H, W)), 0.001, 0.99)
        swir1 = np.clip(bands["swir1"] + rng.normal(0, 0.004, (H, W)), 0.001, 0.99)
        green = np.clip(bands["green"] + rng.normal(0, 0.004, (H, W)), 0.001, 0.99)
        idx = {
            "ndvi": (nir - red) / (nir + red + 1e-6),
            "ndbi": (swir1 - nir) / (swir1 + nir + 1e-6),
            "ndwi": (green - nir) / (green + nir + 1e-6),
        }
        for b, arr in idx.items():
            path = TMP / "rasters" / f"{year}_{b}.tif"
            with rasterio.open(path, "w", driver="GTiff", height=H, width=W, count=1,
                               dtype="float32", crs=CRS, transform=transform,
                               nodata=-9999.0, compress="lzw") as dst:
                dst.write(arr.astype(np.float32), 1)


def make_csv(n_per_year: int = 400) -> Path:
    """Sample points, derive lon/lat from the raster grid, and label by rule."""
    import rasterio
    from rasterio.warp import transform as warp

    rng = np.random.default_rng(11)
    rows = []
    for i, year in enumerate(YEARS):
        for _ in range(n_per_year):
            r = int(rng.integers(PATCH, H - PATCH))
            c = int(rng.integers(PATCH, W - PATCH))
            urban = (((c - 300 - 40 * i) / 150) ** 2 + ((r - 400) / 120) ** 2) < 1
            water = (((c - 550) / 110) ** 2 + ((r - 200) / 90) ** 2) < 1
            veg = (((c - 200) / 220) ** 2 + ((r - 250) / 180) ** 2) < 1
            if water:
                cls = 1
            elif urban:
                cls = 2
            elif veg:
                cls = 4
            else:
                cls = 3
            x = X0 + (c + 0.5) * PX
            y = Y0 - (r + 0.5) * PX
            lon, lat = warp(CRS, "EPSG:4326", [x], [y])
            def val(b):
                with rasterio.open(TMP / "rasters" / f"{year}_{b}.tif") as ds:
                    from rasterio.windows import Window
                    return float(ds.read(1, window=Window(c, r, 1, 1))[0, 0])
            rows.append({
                "year": year, "row": r, "col": c,
                "longitude": lon[0], "latitude": lat[0],
                "NDVI": val("ndvi"), "NDBI": val("ndbi"), "NDWI": val("ndwi"),
                "class_id": cls,
                "class_name": {1: "Water", 2: "Urban", 3: "Soil", 4: "Vegetation"}[cls],
            })
    import pandas as pd
    df = pd.DataFrame(rows)
    path = TMP / "Training_Samples_Vijayawada_AOI.csv"
    df.to_csv(path, index=False)
    print(f"[fixture] {len(df)} samples -> {path}")
    return path


def make_manifest() -> Path:
    bands = {str(y): {} for y in YEARS}
    for y in YEARS:
        for b in BANDS + INDICES:
            p = TMP / "rasters" / f"{y}_{b}.tif"
            bands[str(y)][b] = {"path": str(p), "confidence": "synthetic fixture"}
    manifest = {"years": YEARS, "bands": bands, "note": "synthetic end-to-end test"}
    out = TMP / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out


RUN_CONFIG = "results/dataset/run_config.json"

# everything this synthetic test creates, so the real run is never contaminated
FOOTPRINT = [
    "results/dataset",
    "results/swin_transformer",
    "results/model_comparison.csv",
    "results/model_comparison_e2e.csv",
    "results/model_comparison_with_baselines.csv",
    "results/comparison_overall_accuracy.png",
    "results/comparison_macro_f1.png",
    "results/comparison_cohens_kappa.png",
    "predictions/swin_transformer",
    "maps/swin_transformer",
    "reports/model_comparison_report.md",
    "configs/georag.json",
]


def cleanup() -> None:
    for rel in FOOTPRINT:
        p = ROOT / rel
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists():
            p.unlink()
    print("[cleanup] removed every file this synthetic test created")


def run(step: str, cmd: list) -> None:
    print("\n" + "=" * 70)
    print(f"[step] {step}")
    print("=" * 70)
    r = subprocess.run([sys.executable, "-u"] + cmd, cwd=str(ROOT),
                       capture_output=True, text=True)
    tail = "\n".join((r.stdout or "").strip().splitlines()[-14:])
    print(tail)
    if r.returncode != 0:
        print("STDERR:\n" + "\n".join((r.stderr or "").strip().splitlines()[-25:]))
        raise SystemExit(f"FAILED at step: {step} (exit {r.returncode})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()

    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True)
    make_rasters()
    csv = make_csv()
    manifest = make_manifest()

    run("prepare_training_data", [
        "src/prepare_training_data.py", "--samples", str(csv),
        "--manifest", str(manifest), "--patch-size", str(PATCH),
        "--years", *[str(y) for y in YEARS],
    ])
    run("prepare_image_patches", [
        "src/prepare_image_patches.py", "--config", RUN_CONFIG,
        "--samples", str(csv), "--dump-patches", "4",
    ])
    run("train_swin (1 epoch)", [
        "src/train_swin.py", "--config", RUN_CONFIG, "--protocol", "spatial",
        "--epochs", "1", "--limit-train", "24", "--batch-size", "4",
        "--num-workers", "0", "--no-pretrained", "--tag", "_e2e",
    ])
    run("evaluate_models", [
        "src/evaluate_models.py", "--config", RUN_CONFIG,
        "--protocol", "spatial", "--anchor-year", "2015",
        "--split", "test", "--tag", "_e2e",
    ])
    run("predict_lulc", [
        "src/predict_lulc.py", "--config", RUN_CONFIG, "--models", "swin_transformer",
        "--year", *[str(y) for y in YEARS], "--stride", str(PATCH), "--batch-size", "4",
    ])
    run("temporal_change_analysis", [
        "src/temporal_change_analysis.py", "--model", "swin_transformer",
        "--years", *[str(y) for y in YEARS],
    ])
    run("compare_models", [
        "src/compare_models.py", "--config", RUN_CONFIG, "--protocol", "test",
        "--write-report",
    ])

    print("\n" + "=" * 70)
    print("ALL STEPS COMPLETED")
    print("=" * 70)
    for p in sorted((ROOT / "predictions" / "swin_transformer").glob("*.tif")):
        print(f"  prediction: {p.relative_to(ROOT)}  ({p.stat().st_size:,} bytes)")
    for p in sorted((ROOT / "results" / "swin_transformer" / "temporal").glob("*.csv")):
        print(f"  transition: {p.relative_to(ROOT)}")
    cmp = ROOT / "results" / "model_comparison.csv"
    if cmp.exists():
        print(f"  comparison: {cmp.relative_to(ROOT)}")

    if not args.keep:
        cleanup()
        shutil.rmtree(TMP, ignore_errors=True)
        print("  (synthetic fixture and outputs removed; pass --keep to inspect them)")
    else:
        print("  (--keep: synthetic outputs left in place under results/ and predictions/)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
