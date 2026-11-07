# GeoRAG — Advanced Transformer LULC Training: runbook

Four models: **Swin Transformer**, **Multi-Temporal Swin (MTS)**,
**Dual-Level Attention Lightweight ViT (DLA-LViT)**, **Prithvi-EO 2.0**.

Read `reports/advanced_model_training_report.md` for the findings, the per-model
input requirements and the full architecture documentation. This file is the
operational runbook.

---

## 0. Current state — read this first

`reports/dataset_preparation_report.md` currently says the five required inputs are
**MISSING**, so PHASE 1 is blocked. Nothing has been trained.

Put these in the project root:

```
CORRECTIONS_REQUIRED.md
DATASET_BEFORE_AFTER_COMPARISON.csv
FINAL_DATASET_AUDIT.md
FINAL_DATASET_STATUS.md
Training_Samples_Vijayawada_AOI.csv
```

plus the Landsat stack GeoTIFFs and the NDVI/NDBI/NDWI rasters, then run step 2.

---

## 1. Install

```bash
python -m venv .venv
.venv/Scripts/activate                       # Windows
# source .venv/bin/activate                  # Linux / macOS

pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu121   # CUDA 12.1
#   pip install torch --index-url https://download.pytorch.org/whl/cpu # CPU only

pip install -r requirements.txt

# only if you will fine-tune Prithvi (large dependency):
pip install "terratorch>=1.1"
```

Verify the install, including whether you have a GPU:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python src/train_swin.py --smoke-test        # architecture check, no data needed
```

---

## 2. Inspect the documents and the sample CSV

```bash
python src/inspect_training_data.py
```

Prints, and writes to `reports/dataset_preparation_report.md`:

* which documents exist (and which are missing),
* CSV schema, per-year and per-class counts measured from the file,
* class-id ↔ class-name conflicts (the "conflicting class mappings" issue),
* NaN / constant / out-of-range feature diagnostics,
* the input-schema finding: 3 CSV columns vs 7 raster bands vs 9 expected.

Exits non-zero when an input is absent so it can gate the rest of the pipeline.

---

## 3. Verify the rasters and decide the input schema

```bash
# (a) propose a manifest from filenames
python src/prepare_training_data.py --autodetect --data-root "D:/GeoRAG/rasters"

# (b) CONFIRM every path in results/dataset/raster_manifest.json against the audit,
#     then re-validate; this also writes configs/georag.json
python src/prepare_training_data.py --manifest results/dataset/raster_manifest.json
```

Checks performed, per year:

* every required band exists and is readable,
* all rasters share one CRS / transform / shape (`compare_grids`),
* measured value range per band, with a unit verdict (0–1 vs ×10000 vs kelvin),
* **georeferencing**: CSV `row`/`col` recomputed from `longitude`/`latitude`
  through the raster geotransform. Median error must be ≤ 1 px for ≥ 95 % of
  samples. A failure means labels and imagery are on different grids — stop.

Blocking problems are listed and the script exits non-zero.

---

## 4. Build the patch index

```bash
python src/prepare_image_patches.py
#   --dump-patches 16   also save 16 sample patches to results/dataset/sample_patches.npz
#   --background        keep class 0 as a fifth class
#   --match-m 30        cross-year pairing tolerance in metres
```

Produces `results/dataset/patch_index.jsonl`: one record per (location, target
year) with every available `(year, row, col)` frame.

* Splits are spatial blocks of `patch_size × 2`; patches crossing a block edge are
  dropped, so no training pixel is inside a test patch window.
* Cross-year identity is matched in **projected metres**, not row/col.
* Class 0 is excluded from supervision by default.

Inspect `results/dataset/patch_index_summary.json` for the year × split × class
cross-tabs before training.

---

## 5. Smoke-test each architecture

```bash
python src/train_swin.py     --smoke-test
python src/train_mts.py      --smoke-test
python src/train_dla_lvit.py --smoke-test
python src/train_prithvi.py  --smoke-test
```

Each builds the model, runs a real forward + backward on random tensors, prints the
parameter count and per-patch latency. No dataset is touched.

---

## 6. Train

Same-year, spatially separated:

```bash
python src/train_swin.py     --protocol spatial --anchor-year 2015
python src/train_mts.py      --protocol spatial --anchor-year 2015
python src/train_dla_lvit.py --protocol spatial --anchor-year 2015
python src/train_prithvi.py  --protocol spatial --anchor-year 2015
```

Future-year temporal validation — run **all three protocols per model**:

```bash
for M in swin mts dla_lvit; do
  python src/train_${M}.py --protocol temporal --train-years 2015        --test-year 2020
  python src/train_${M}.py --protocol temporal --train-years 2015        --test-year 2025
  python src/train_${M}.py --protocol temporal --train-years 2015 2020   --test-year 2025
done
```

The runner prints how many ground locations are shared between the training years
and the test year: that protocol is a genuine future-year transfer test but is
**not** spatially independent.

Useful flags: `--epochs --batch-size --lr --num-workers --device --no-amp
--no-pretrained --limit-train --tag`.

---

## 7. Evaluate on one common protocol

```bash
python src/evaluate_models.py --protocol spatial  --anchor-year 2015 --split test
python src/evaluate_models.py --protocol temporal --train-years 2015 --test-year 2025
```

Re-runs identical evaluation from each `best.pt`: OA, macro P/R/F1, weighted F1,
Cohen's kappa, per-class P/R/F1, confusion matrix, parameter count, inference
latency, throughput, peak GPU memory.

---

## 8. Maps, change analysis, comparison

```bash
python src/predict_lulc.py --models swin_transformer mts --year 2015 2020 2025
python src/temporal_change_analysis.py --model swin_transformer --years 2015 2020 2025
python src/compare_models.py --baselines results/rf_xgb_baseline.csv --write-report
```

* `predict_lulc.py` defaults to `--mode block`: non-overlapping tiled windows, each
  window's class written to every pixel → a **dense** map whose areas are additive.
  `--mode center --stride 112` gives a sparse sampled map instead.
* Area maths uses the raster's own projected CRS (0.0009 km²/pixel at 30 m).
* `compare_models.py` never overwrites your RF/XGBoost files; it merges them into
  `results/model_comparison_with_baselines.csv`.

---

## 9. Verify the pipeline without your data

```bash
python tests/test_pipeline_e2e.py          # ~3-5 min on CPU
```

Builds synthetic rasters + CSV, runs prepare → patches → 1 epoch of Swin →
evaluate → predict → change analysis → compare, then deletes everything it
created so `results/` stays clean.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Raster manifest not found` | run step 3; confirm the autodetected paths |
| `Cannot build the input channel stack` | a band is missing for some year — the message names it |
| `CSV row/col disagree with longitude/latitude` | labels and imagery are on different grids; do not train |
| `Prithvi-EO 2.0 is NOT compatible with the configured channels` | set `input_bands` to the 6 HLS-order bands; Thermal cannot substitute |
| `terratorch is required` | `pip install "terratorch>=1.1"` |
| Very slow epochs | you are on CPU; check `torch.cuda.is_available()`. Expect minutes per epoch at 224 px |
| CUDA out of memory | lower `--batch-size` (halve it), or lower `patch_size` in the config |

---

## Scientific caveat

Every number these scripts produce describes **model predictions**, not verified
ground truth. The class labels are the project-owner-approved working convention and
have not been independently validated. Source-imagery calibration and QA/cloud-mask
provenance are incomplete per the audit. Do not report land-use-change conclusions
until those gaps are closed.
