#!/usr/bin/env python
"""PHASE 10 - generate full LULC prediction maps by sliding-window inference.

Two output modes:

``--mode block`` (default)
    The raster is tiled with non-overlapping ``patch_size`` windows and each
    window's predicted class is written to EVERY pixel of that window. The map is
    DENSE and the windows tile the raster exactly, so class areas and transition
    matrices are complete and additive. This is the mode to use for change
    analysis and area budgets.

``--mode center``
    Only the centre pixel of each window is labelled, on a ``--stride`` grid.
    Denser geometry per window but the map is SPARSE: unpredicted pixels stay
    255 (nodata). Use it when you need a sampled map instead of a full one.

Output is a MODEL PREDICTION written in the reference raster's own CRS and grid.
It is not a land-cover map validated against ground truth.

Commands
--------
    python src/predict_lulc.py --models swin_transformer --year 2025
    python src/predict_lulc.py --models swin_transformer mts --year 2015 2020 2025
    python src/predict_lulc.py --models swin_transformer --year 2025 --mode center --stride 112

Outputs
-------
    predictions/<model>/lulc_<year>.tif (+ _meta.json)
    maps/<model>/lulc_<year>.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from georag.paths import MAPS_DIR, PREDICTIONS_DIR, RESULTS_DIR, bootstrap_import_path, ensure_dirs, rel  # noqa: E402

bootstrap_import_path()

from georag.config import CLASS_MAP, RunConfig, index_to_id, n_classes  # noqa: E402
from georag.data import compute_channel_stats  # noqa: E402
from georag.geo import read_grid_meta, read_patch  # noqa: E402
from georag.index_store import PATCH_INDEX_JSONL, load_records  # noqa: E402
from georag.plotting import plot_lulc_map  # noqa: E402
from georag.runner import load_manifest, resolve_band_paths  # noqa: E402
from georag.temporal import pixel_area_km2, write_lulc_geotiff  # noqa: E402
from georag.trainer import accepts_kwarg, pick_device, set_seed  # noqa: E402

TEMPORAL_MODELS = {"mts", "prithvi"}
PRITHVI_BANDS = ["blue", "green", "red", "nir", "swir1", "swir2"]


def build_model(key: str, cfg, nc: int, ch: int, device, ckpt_path: Path):
    if key == "swin_transformer":
        from models.swin_transformer.model import build_model
        m = build_model(cfg, nc, ch)
    elif key == "mts":
        from models.mts.model import build_model
        m = build_model(cfg, nc, ch)
    elif key == "dla_lvit":
        from models.dla_lvit.model import build_model
        m = build_model(cfg, nc, ch)
    elif key == "prithvi":
        from models.prithvi.model import build_model
        m = build_model(cfg, nc, ch)
    else:
        raise ValueError(f"unknown model {key}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    m.load_state_dict(ckpt["model_state"])
    return m.to(device).eval(), ckpt


def tile_origins(length: int, patch: int) -> List[int]:
    """Window top-left origins that tile ``length`` exactly (last one clamped)."""
    if length <= patch:
        return [0]
    origins = list(range(0, length - patch + 1, patch))
    if origins[-1] + patch < length:
        origins.append(length - patch)
    return origins


def center_grid(height: int, width: int, stride: int, half: int) -> List[Tuple[int, int]]:
    rows = list(range(half, max(height - half, half + 1), stride))
    cols = list(range(half, max(width - half, half + 1), stride))
    return [(r, c) for r in rows for c in cols]


@torch.no_grad()
def predict_year(key: str, cfg, manifest, year: int, mode: str, stride: int,
                 device, batch_size: int, mean, std):
    bands = list(PRITHVI_BANDS) if key == "prithvi" else list(cfg.input_bands)
    frames = [y for y in cfg.years if y <= year][-int(cfg.temporal_frames):]
    if key not in TEMPORAL_MODELS:
        frames = [year]
    if not frames:
        raise SystemExit(f"No frames available for {year}; check cfg.years.")
    print(f"[predict] {key} {year}: frames {frames}, {len(bands)} bands, mode={mode}")

    paths_by_year = resolve_band_paths(manifest, frames, bands)
    ref_path = next(iter(paths_by_year[frames[-1]].values()))
    grid = read_grid_meta(ref_path)
    ph = cfg.patch_size
    half = ph // 2

    if mode == "block":
        origins = [(r, c) for r in tile_origins(grid.height, ph)
                   for c in tile_origins(grid.width, ph)]
        centres = [(r + half, c + half) for r, c in origins]
    else:
        origins = [None] * 0
        centres = center_grid(grid.height, grid.width, stride, half)
        origins = []

    print(f"[predict] {len(centres):,} windows on {grid.height}x{grid.width} "
          f"(patch {ph}, stride {stride if mode == 'center' else ph})")

    nc = n_classes(cfg.include_background)
    ckpt_path = RESULTS_DIR / key / "checkpoints" / "best.pt"
    model, _ = build_model(key, cfg, nc, len(bands), device, ckpt_path)

    mean_t = np.asarray(mean, dtype=np.float32)
    std_t = np.asarray(std, dtype=np.float32)
    out = np.full((grid.height, grid.width), 255, dtype=np.uint8)
    use_yf = accepts_kwarg(model, "year_frac")
    lo, hi = min(cfg.years), max(cfg.years)
    span = max(hi - lo, 1)
    id_map = index_to_id(cfg.include_background)

    for start in range(0, len(centres), batch_size):
        chunk = centres[start:start + batch_size]
        imgs = np.full((len(chunk), len(frames), len(bands), ph, ph),
                       np.nan, dtype=np.float32)
        for i, (r, c) in enumerate(chunk):
            for t, y in enumerate(frames):
                for b_i, b in enumerate(bands):
                    imgs[i, t, b_i] = read_patch(paths_by_year[y][b], r, c, ph)[0]
        normed = (imgs - mean_t[None, None, :, None, None]) / std_t[None, None, :, None, None]
        normed = np.nan_to_num(normed, nan=0.0)
        x = torch.from_numpy(normed).to(device)
        m = torch.ones(len(chunk), len(frames), device=device)
        if use_yf:
            yf = torch.tensor([[(y - lo) / span for y in frames]], device=device,
                              dtype=torch.float32).repeat(len(chunk), 1)
            logits = model(x, m, year_frac=yf)
        else:
            logits = model(x, m)
        idx = logits.float().softmax(dim=1).cpu().numpy().argmax(axis=1)

        for i, (r, c) in enumerate(chunk):
            cid = id_map[int(idx[i])]
            if mode == "block":
                r0, c0 = r - half, c - half
                r1, c1 = min(r0 + ph, grid.height), min(c0 + ph, grid.width)
                if r1 > r0 and c1 > c0:
                    out[r0:r1, c0:c1] = cid
            else:
                out[r, c] = cid

    if mode == "center":
        frac = float((out != 255).mean())
        print(f"[predict] center mode labelled {frac:.2%} of pixels "
              "(sparse by design; use --mode block for a dense map)")
    return out, ref_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/georag.json")
    ap.add_argument("--models", nargs="*", default=["swin_transformer"],
                    choices=["swin_transformer", "mts", "dla_lvit", "prithvi"])
    ap.add_argument("--years", nargs="*", type=int, default=None)
    ap.add_argument("--year", nargs="*", type=int, default=None, help="alias of --years")
    ap.add_argument("--mode", default="block", choices=["block", "center"],
                    help="block = dense tiled map (default); center = sparse centres")
    ap.add_argument("--stride", type=int, default=None,
                    help="centre spacing, only used with --mode center")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    ensure_dirs()
    cfg_path = Path(args.config)
    if not cfg_path.exists():
        raise SystemExit(f"Config not found: {cfg_path}. Run prepare_image_patches.py first.")
    cfg = RunConfig.from_json(cfg_path)
    years = args.year or args.years or list(cfg.years)
    stride = args.stride or max(1, cfg.patch_size // 2)
    device = pick_device(args.device)
    set_seed(cfg.seed)
    manifest = load_manifest(cfg)

    records = load_records(PATCH_INDEX_JSONL)
    train_recs = records[records["split"] == "train"]
    if len(train_recs) == 0:
        train_recs = records

    for key in args.models:
        ckpt_path = RESULTS_DIR / key / "checkpoints" / "best.pt"
        if not ckpt_path.exists():
            print(f"[skip] {key}: no best.pt checkpoint at {rel(ckpt_path)}")
            continue
        bands = list(PRITHVI_BANDS) if key == "prithvi" else list(cfg.input_bands)
        band_paths = resolve_band_paths(manifest, cfg.years, bands)
        mean, std = compute_channel_stats(train_recs, band_paths, bands,
                                          cfg.patch_size, n_samples=200, seed=cfg.seed)

        # all model maps must share one grid or change analysis is meaningless
        ref_year = max(years)
        ref_paths = resolve_band_paths(manifest, [ref_year], bands)[ref_year]
        ref = read_grid_meta(next(iter(ref_paths.values())))

        for year in years:
            arr, _ = predict_year(key, cfg, manifest, year, args.mode, stride,
                                  device, args.batch_size, mean, std)
            arr_ref = arr
            if arr.shape != (ref.height, ref.width):
                print(f"[predict] {year} map is {arr.shape}, reference is "
                      f"{(ref.height, ref.width)}; pasting into the reference grid")
                arr_ref = np.full((ref.height, ref.width), 255, dtype=np.uint8)
                h = min(ref.height, arr.shape[0])
                w = min(ref.width, arr.shape[1])
                arr_ref[:h, :w] = arr[:h, :w]

            tif = PREDICTIONS_DIR / key / f"lulc_{year}.tif"
            write_lulc_geotiff(tif, arr_ref, ref)
            area, how = pixel_area_km2(ref)
            labelled = int((arr_ref != 255).sum())
            lulc = int(((arr_ref >= 1) & (arr_ref <= 4)).sum())
            fracs = {}
            for cid in (1, 2, 3, 4):
                fracs[CLASS_MAP[cid]] = int((arr_ref == cid).sum()) / max(lulc, 1)
            plot_lulc_map(arr_ref, MAPS_DIR / key / f"lulc_{year}.png",
                          f"{key} predicted LULC {year} (model output, unverified)",
                          class_fractions=fracs)
            print(f"[out] {rel(tif)}  labelled={labelled:,} px "
                  f"({labelled / max(arr_ref.size, 1):.1%} of raster), "
                  f"pixel area={area:.8f} km2 ({how})")

            meta = {
                "model": key, "year": year, "mode": args.mode,
                "stride": stride if args.mode == "center" else cfg.patch_size,
                "predictions_file": str(tif), "grid": ref.as_dict(),
                "labelled_pixels": labelled, "labelled_fraction": labelled / max(arr_ref.size, 1),
                "class_fractions": fracs, "pixel_area_km2": area,
                "pixel_area_source": how,
                "total_area_km2": labelled * area,
                "caveat": ("Model predictions, not verified ground truth. Land-use "
                           "change conclusions remain provisional until calibration "
                           "and QA-masking provenance are resolved."),
                "normalization": {"mean": mean, "std": std, "bands": bands},
            }
            with open(PREDICTIONS_DIR / key / f"lulc_{year}_meta.json", "w",
                      encoding="utf-8") as fh:
                json.dump(meta, fh, indent=2, default=str)

    print("\nNext: python src/temporal_change_analysis.py --model swin_transformer")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
