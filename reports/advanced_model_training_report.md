# GeoRAG — Advanced Transformer Model Training Report

**Project:** GeoRAG — AI-Powered Geospatial Decision Support System for Sustainable
Land-Use and Urban Planning
**Study area:** Vijayawada, Andhra Pradesh, India (Landsat, 30 m, 2015 / 2020 / 2025)
**Scope of this report:** PHASE 1–4 completion status, per-model input requirements,
the exact architecture implemented for each model, verification evidence, and the
step-by-step commands.

> **This report contains no model results.** No model has been trained on the
> Vijayawada dataset, because the dataset files were not present in the project
> folder when this work was done. Everything below is either a measured fact about
> the code, or an explicit statement of what is blocked and why.

---

## 1. PHASE 1 status — BLOCKING FINDING

The five uploaded files were **not present** in the GeoRAG Member 2 project folder.

| Required input | Status |
|---|---|
| `CORRECTIONS_REQUIRED.md` | **MISSING** |
| `DATASET_BEFORE_AFTER_COMPARISON.csv` | **MISSING** |
| `FINAL_DATASET_AUDIT.md` | **MISSING** |
| `FINAL_DATASET_STATUS.md` | **MISSING** |
| `Training_Samples_Vijayawada_AOI.csv` | **MISSING** |

`src/inspect_training_data.py` verifies this and exits non-zero, listing every
absent file. It does **not** assume or reconstruct their contents.

**Consequence:** the audit's specific findings (raster paths, calibration
provenance, QA/cloud-mask status, 693×669 vs 743×743 grid conflict) could not be
read or reconciled against real files. They are therefore treated as *reported
constraints* and enforced structurally in code (§3), not "verified" here.

**What is NOT blocked.** The complete pipeline is implemented and verified end to
end on synthetic data (see §6). Every script is data-driven: point it at your
rasters and CSV and it runs. Nothing fabricates data, and every missing input
produces a specific, actionable error instead of a silent default.

---

## 2. Dataset facts and the core input-schema problem

From the project brief (to be re-confirmed against the audit once available):

| Year | Samples |
|---|---|
| 2015 | 71,743 |
| 2020 | 61,964 |
| 2025 | 32,085 |
| **Total** | **165,792** |

CSV columns: `year, row, col, longitude, latitude, NDVI, NDBI, NDWI, class_id, class_name`

### The problem, stated precisely

| Source | Channels available |
|---|---|
| The CSV | **3** (NDVI, NDBI, NDWI) |
| The Landsat raster stacks | **7** (Blue, Green, Red, NIR, SWIR1, SWIR2, Thermal) |
| The index rasters | **3** (NDVI, NDBI, NDWI) |
| The old training builder expected | **9** |

A transformer needs image patches, not tabular rows. **The CSV cannot be the model
input.** It supplies *labels and pixel coordinates only*.

### The resolution adopted (no invention, no fabrication)

1. **The CSV is a label/coordinate inventory.** `year, row, col` locate each
   labelled pixel inside that year's raster grid.
2. **Patches are cropped from the real rasters** — a `patch_size × patch_size`
   window centred on the labelled pixel, read per band per year.
3. **Available channels are the 10 that actually exist**: the 7 spectral bands plus
   the 3 index rasters. Nothing is padded, interpolated or invented. If a band
   raster is missing, the run stops and names it.
4. **Row/col is never treated as a spatial neighbourhood.** Adjacent CSV rows are
   *not* rearranged into a patch — that would fabricate spatial structure.
5. **Cross-year identity is resolved in metres**, not by row/col, because the three
   rasters have different shapes and origins (§3.2).

---

## 3. Restrictions from the brief, and how each is enforced in code

| Restriction | Enforcement |
|---|---|
| Do not invent missing spectral bands | `runner.resolve_band_paths` fails with the exact missing band list; Prithvi refuses to run unless its 6 true bands exist |
| Do not fill invalid index values with zeros | NaN is preserved; patches with < 80 % finite pixels are **rejected** (`max_nan_fraction`), and the number skipped is reported |
| Do not create artificial spatial neighbourhoods | Patches always come from raster windows, never from CSV row order |
| Do not change original labels or class IDs | `class_id` is preserved everywhere; predictions are written back as `class_id`; the 4-class model index is an internal detail |
| Do not treat all finite cells as valid observations | `max_nan_fraction` rejection + per-band nodata handling + the documented provenance gap |
| Do not use the 2025 743×743 raster as a replacement for 693×669 without verifying alignment | No cross-year substitution anywhere; per-year grids are read independently and cross-year pairing is done in projected metres with a tolerance |
| Do not claim a model is trained before it completes | No results are reported in this document |

### 3.1 Class codebook (project-owner-approved working convention)

| id | name |
|---|---|
| 0 | Background / Unclassified |
| 1 | Water |
| 2 | Urban |
| 3 | Soil |
| 4 | Vegetation |

Class 0 means *not labelled*, not a land-cover type, so it is **excluded from
supervision** by default (`--background` keeps it as a 5th class). The four
supervised classes are trained as a 4-way problem.

**No thematic label has been independently verified against ground truth.** These
are the owner's approved working convention, and every output says so.

### 3.2 Spatial and temporal integrity

* **Split by spatial block, never by pixel.** Blocks are
  `patch_size × block_multiplier` (default 2 → 448 px ≈ 13.4 km). A sample is kept
  only if its whole patch window lies inside one block, so **no training pixel can
  fall inside a test patch**. Block-to-split assignment is a greedy pass that
  matches the requested 70/15/15 by sample count.
* **One physical location belongs to exactly one split.** Splits are assigned at
  *location* level, so a location cannot leak across splits via a different year.
* **Temporal protocols are labelled honestly.** "Train 2015 → test 2020" reuses the
  same ground locations across years by design. It is a genuine *future-year
  transfer* test but **not** a spatially independent one, so the runner prints the
  exact count of shared locations and the code keeps it separate from same-year
  results.

---

## 4. Model-specific input preparation

Each model gets the input it actually needs. This is the PHASE 3 decision table.

| Model | Temporal input | Input channels used | Pretrained weights | Band adaptation |
|---|---|---|---|---|
| **Swin Transformer** | 1 frame (target year) | 10 (7 spectral + 3 index) | ImageNet (`timm`) | `adapt_input_conv` repeats + rescales the 3-channel stem to 10 |
| **Multi-Temporal Swin (MTS)** | up to 3 frames (years ≤ target) | 10 per frame | ImageNet Swin encoder, shared across time | same, shared weights across timesteps |
| **DLA-LViT** | 1 frame (target year) | 10 | none (from scratch) | 3→2 stride conv stem accepts any channel count natively |
| **Prithvi-EO 2.0** | up to 3 frames | **exactly 6**, HLS order: Blue, Green, Red, Narrow-NIR, SWIR1, SWIR2 | official IBM/NASA weights via TerraTorch | Thermal is **excluded**, never substituted |

### Prithvi-EO 2.0 — verified contract

Verified against the official model card (`ibm-nasa-geospatial/Prithvi-EO-2.0-300M`):

* ViT + MAE, **3-D** patch and positional embeddings → input is a *sequence* of T images.
* Pretrained on NASA HLS v2, 30 m, 4.2 M samples.
* Band order: **Blue, Green, Red, Narrow NIR, SWIR 1, SWIR 2**.
* Per-band normalisation (reflectance ×10000): mean `[1087, 1342, 1433, 2734, 1958, 1363]`,
  std `[2248, 2179, 2178, 1850, 1242, 1049]`; nodata −9999 → 0.0001 before normalising.
* Patch 16, pretrained at 224×224 with 4 frames; robust to other frame counts.
* Loading route: `terratorch.registry.BACKBONE_REGISTRY` (`prithvi_eo_v2_300[_tl]`).

**Landsat compatibility.** Landsat 8/9 OLI bands map 1:1 onto the six HLS channels
(Landsat B5 is the NIR that HLS "Narrow NIR" is derived from), and 2015/2020/2025
are all OLI acquisitions, so the mapping is consistent across years.

**Two hard preconditions, both checked at runtime:**
1. Values must be in **reflectance × 10000**. `src/georag/prepare_units.py`
   *measures* your rasters and prints a verdict; it never assumes.
2. Thermal is not an input channel.

If either fails, `train_prithvi.py` stops with the exact reason. **No other model
is silently substituted** — that is an explicit requirement and is enforced in code.

---

## 5. Architectures implemented

All four share one interface — `logits = model(image, temporal_mask)` with
`image` of shape `(B, T, C, H, W)` — which is what makes the comparison controlled.
All are **patch-level image classification**, not semantic segmentation (§5.5).

### 5.1 Swin Transformer (`models/swin_transformer/model.py`)

`timm` Swin (tiny/small/base, `patch4_window7_224`), ImageNet pretrained, stem
adapted to N channels, fresh `LayerNorm → Dropout → Linear` head. 27.5 M parameters
for `swin_tiny` at 10 channels.

### 5.2 Multi-Temporal Swin — MTS (`models/mts/model.py`) — **custom architecture**

**Not a reproduction of any paper.** It combines two published building blocks
(Swin encoder; standard Transformer encoder layer) and the fusion below is defined
here, in code:

1. **Shared spatial encoder** — one Swin backbone, weights shared across timesteps,
   so parameter count does not grow with T. `f_t = Swin(x_t)`.
2. **Temporal delta branch** — `d_t = f_t − f_{t−1}`, `d_0 = 0`. A first-order
   temporal difference embedding encoding *what changed* — the signal change
   detection needs. A delta token is valid only when both frames exist.
3. **Token sequence** — `[f_0..f_{T−1}, d_0..d_{T−1}]` + learnable per-frame
   positions + separate per-delta positions + a frame-vs-delta type embedding.
4. **Temporal Transformer** — 2 pre-norm layers, 8 heads, GELU, FFN×2, with a
   `key_padding_mask` from frame availability: an absent year can never influence
   another token's attention.
5. **Masked dual pooling + head** —
   `z = [masked_mean(frames); masked_mean(deltas)]`, `logits = Linear(LN(Dropout(z)))`.
   A fully-masked group is zero-filled, never fabricated, so T=1 degrades gracefully
   to the single-temporal case.

36.99 M parameters at 10 channels, 3 frames.

### 5.3 DLA-LViT (`models/dla_lvit/model.py`) — **proposed architecture**

"Dual-Level Attention Lightweight ViT" is not one uniquely specified published
architecture, so this file **defines** it. Dual attention means:

* **Level 1 — spatial (token) attention with spatial-reduced keys/values.**
  Global MHSA over the token grid, but K/V computed from a stride-`sr_ratio`
  reduction. On a 224² patch at stage 1 (`r=7`): 64 keys vs 3136 tokens — a ~49×
  reduction of the attention matrix area. Long-range mixing is preserved; only the
  key/value set is cheaper.
* **Level 2 — feature/channel attention.** Squeeze-excitation: an avg+max pooled
  per-channel descriptor → bottleneck MLP → sigmoid → channel rescaling. This
  re-weights *which* channels matter, complementing *where* attention goes.

Block: `x + Spatial(LN(x)); x + Channel(LN(x)); x + MLP(LN(x))`, with a depthwise
conv inside the MLP for local inductive bias. 2×2 patch merging gives a 4-stage
pyramid `(64,128,256,384)` with depths `(2,2,4,2)`. Conv stem (stride 4) accepts any
channel count. **7.57 M parameters** — 3.6× smaller than Swin-T. Trained from
scratch (no pretrained weights exist for it).

### 5.4 Prithvi-EO 2.0 (`models/prithvi/model.py`)

Official backbone via TerraTorch + published normalisation buffers + mean-pooled
patch tokens + linear head. Supports the `_tl` variants (temporal/location
metadata), an optional normalised-year coordinate input, and linear probing
(`--frozen-backbone`).

### 5.5 Classification vs segmentation — stated explicitly

All four are **patch-level classification**: one label per `patch_size²` window,
attached to the centre pixel at inference. Reasons:

* The audit dataset provides **point labels** (`row`, `col`, `class_id`), not dense
  masks. A segmentation decoder needs dense masks; synthesising them from points
  would assume every pixel in a patch shares the centre pixel's class — an
  assumption the dataset does not support.
* Identical protocol across all four models is what makes their metrics comparable.

---

## 6. Verification evidence (actually executed)

Environment measured on this machine: Python 3.13.3, **no CUDA device**
(`torch.cuda.is_available() == False`), so all checks ran on CPU.

| Check | Result |
|---|---|
| `compileall` over `src/` + `models/` (33 files) | **PASS** |
| Swin smoke test: forward + backward + timing | **PASS** — 27.535 M params, 374.7 ms/patch |
| MTS smoke test (T=3, one frame masked) | **PASS** — 36.989 M params, 281.1 ms/patch |
| DLA-LViT smoke test | **PASS** — 7.571 M params, 124.9 ms/patch |
| Prithvi smoke test | **BLOCKED** — `terratorch` not installed (optional heavy dep). Stops with an actionable message rather than substituting a model |
| Full pipeline on synthetic data: prepare → patches → train 1 epoch → evaluate → predict → change analysis → compare | **PASS** — all stages exited 0 and produced every artifact (`E2E_EXIT=0`), re-run from scratch after the dense-map rewrite |
| Area arithmetic cross-check | **PASS** — 46,080 changed px × 0.0009 km² = 41.47 km², matching the reported total exactly |
| Georeferencing check (CSV row/col vs lon/lat) | **PASS** — median 0.71 px error, 100 % within 1 px |
| Dense map coverage / area maths | **PASS** — 100 % of pixels labelled, 0.0009 km²/pixel for 30 m UTM |

Bugs found and fixed by these tests (all real, all would have corrupted results):

1. **`pixel_size` read `transform[0]` (the x-origin) instead of `transform[1]`.**
   Every area would have been wrong by ~10⁴× (21 km²/pixel instead of 0.0009).
2. MTS temporal-type embedding had a rank mismatch → crashed on any 3-frame input.
3. DLA-LViT patch merging hard-coded `2×dim`, incompatible with dims `(…,384)`.
4. Timing probe passed a 1-D mask where models expect `(B, T)`.
5. `resolve_band_paths` was called with a scalar year by `predict_lulc`/`prepare_units`.
6. `--manifest` was validated but never persisted to the default path.
7. Maps were sparse (centre-pixel only) → areas not additive. Now dense block tiling.
8. Synthetic test could have contaminated real `results/` — it now cleans its footprint
   (the footprint list was itself incomplete, missing `model_comparison_e2e.csv`, and
   has been completed).

**Not verified, and why:** no real data, so no real accuracy, no real LULC map, no
real change statistics. Prithvi fine-tuning is unverified without TerraTorch and the
official weights.

---

## 7. Commands

```bash
# ---------- setup ----------
python -m venv .venv
.venv/Scripts/activate                      # Windows
# source .venv/bin/activate                 # Linux/macOS
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu121   # CUDA
#   pip install torch --index-url https://download.pytorch.org/whl/cpu # CPU only
pip install -r requirements.txt

# ---------- PHASE 1: inspect the uploaded documents ----------
python src/inspect_training_data.py
python src/inspect_training_data.py --csv path/to/Training_Samples_Vijayawada_AOI.csv --docs-dir .

# ---------- PHASE 2/3: verify schema, grids, alignment, georeferencing ----------
python src/prepare_training_data.py --autodetect --data-root "D:/GeoRAG/rasters"
#   then CONFIRM every path in results/dataset/raster_manifest.json against the audit
python src/prepare_training_data.py --manifest results/dataset/raster_manifest.json

# ---------- PHASE 4: patch index, spatial splits, temporal pairing ----------
python src/prepare_image_patches.py

# ---------- verify each architecture without training ----------
python src/train_swin.py    --smoke-test
python src/train_mts.py     --smoke-test
python src/train_dla_lvit.py --smoke-test
python src/train_prithvi.py --smoke-test          # needs: pip install "terratorch>=1.1"

# ---------- PHASE 5-8: train ----------
python src/train_swin.py       --protocol spatial --anchor-year 2015
python src/train_dla_lvit.py   --protocol spatial --anchor-year 2015
python src/train_mts.py        --protocol spatial --anchor-year 2015
python src/train_prithvi.py    --protocol spatial --anchor-year 2015

# temporal validation protocols (run per model)
python src/train_swin.py --protocol temporal --train-years 2015 --test-year 2020
python src/train_swin.py --protocol temporal --train-years 2015 --test-year 2025
python src/train_swin.py --protocol temporal --train-years 2015 2020 --test-year 2025

# ---------- PHASE 9: evaluation ----------
python src/evaluate_models.py --protocol spatial --anchor-year 2015 --split test
python src/evaluate_models.py --protocol temporal --train-years 2015 --test-year 2025

# ---------- PHASE 10: maps, change analysis, comparison ----------
python src/predict_lulc.py --models swin_transformer mts --year 2015 2020 2025
python src/temporal_change_analysis.py --model swin_transformer --years 2015 2020 2025
python src/compare_models.py --baselines results/rf_xgb_baseline.csv --write-report
```

### Batching / memory

`--batch-size` defaults to 16. On a 12 GB GPU you can usually push Swin-T to 32 at
224 px; MTS needs roughly 3× the activations for 3 frames. The runner measures
available VRAM and prints a suggested ceiling; mixed precision is on by default
(`--no-amp` to disable).

---

## 8. Outputs and the scientific caveat

```
results/<model>/     metrics_<protocol>.json, confusion_matrix_<protocol>_<split>.png,
                     training_curves_<protocol>.png, training_history.{json,csv},
                     predictions_<protocol>_<split>.npz, checkpoints/{best,last}.pt
results/<model>/temporal/  transition_<a>_<b>.csv, class_areas.csv,
                           headline_changes.json, transition_*.png
results/model_comparison.csv
predictions/<model>/ lulc_<year>.tif (+ _meta.json)
maps/<model>/        lulc_<year>.png, change_<a>_<b>.tif
reports/             advanced_model_training_report.md, dataset_preparation_report.md,
                     model_comparison_report.md
```

Your existing RF/XGBoost results are **read-only**. `compare_models.py --baselines`
merges them into a separate `model_comparison_with_baselines.csv`; nothing is
overwritten.

**Caveat carried through every artifact.** Every metric describes *model predictions*,
not verified ground truth. No scientific land-use-change conclusion should be drawn
until the source-imagery calibration, label codebook and QA/cloud-mask provenance
gaps identified in the audit are resolved. The scripts print this caveat, the JSON
metadata carries it, and the report states it.
