"""Shared orchestration for the four training scripts.

Each ``train_*.py`` is a thin wrapper: it selects a model builder and calls
``train_and_evaluate`` here. That guarantees all four models see identical data,
identical splits, identical losses, schedules, metrics and reporting - which is
the only way their comparison means anything.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .config import RunConfig, id_to_index, index_to_name, n_classes
from .data import (
    LULCPatchDataset,
    SafeDataset,
    build_records,
    compute_channel_stats,
    make_loader,
    make_temporal_protocol,
)
from .geo import RasterGrid, read_grid_meta
from .index_store import (
    PATCH_INDEX_JSONL,
    RASTER_MANIFEST,
    load_json,
    load_records,
    save_json,
)
from .metrics import compute_metrics, format_metrics_table
from .paths import (
    CONFIGS_DIR,
    MAPS_DIR,
    MODELS_DIR,
    PREDICTIONS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    RESULTS_DIR,
    ensure_dirs,
    rel,
)
from .plotting import plot_confusion_matrix, plot_training_history
from .trainer import (
    device_report,
    fit,
    measure_inference,
    pick_device,
    set_seed,
    suggest_batch_size,
)

DEFAULT_CONFIG = CONFIGS_DIR / "georag.json"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    g = parser.add_argument_group("run")
    g.add_argument("--config", default=str(DEFAULT_CONFIG),
                   help="run config JSON (written by prepare_image_patches.py)")
    g.add_argument("--protocol", default="spatial",
                   choices=["spatial", "temporal"],
                   help="'spatial' = same-year spatially separated train/val/test; "
                        "'temporal' = train on earlier years, test on a later year")
    g.add_argument("--train-years", nargs="*", type=int, default=None,
                   help="for --protocol temporal, e.g. --train-years 2015 (train) "
                        "--test-year 2020")
    g.add_argument("--test-year", type=int, default=None,
                   help="for --protocol temporal: the unseen future year")
    g.add_argument("--anchor-year", type=int, default=None,
                   help="for --protocol spatial: which year's labels to evaluate")
    g.add_argument("--epochs", type=int, default=None)
    g.add_argument("--batch-size", type=int, default=None)
    g.add_argument("--lr", type=float, default=None)
    g.add_argument("--num-workers", type=int, default=None)
    g.add_argument("--device", default=None, help="cuda | cuda:0 | cpu")
    g.add_argument("--no-amp", action="store_true")
    g.add_argument("--no-pretrained", action="store_true",
                   help="random init instead of pretrained weights")
    g.add_argument("--limit-train", type=int, default=None,
                   help="debug: cap training records")
    g.add_argument("--tag", default="", help="suffix for output file names")
    g.add_argument("--seed", type=int, default=None)
    g.add_argument("--smoke-test", action="store_true",
                   help="build the model and run one forward/backward on random "
                        "tensors. Needs no dataset - use it to verify the code.")
    return parser


def load_config(args) -> RunConfig:
    path = Path(args.config)
    if path.exists():
        cfg = RunConfig.from_json(path)
    else:
        cfg = RunConfig()
        print(f"[config] {path} not found, using defaults")
    for attr in ("epochs", "batch_size", "lr", "num_workers", "seed"):
        v = getattr(args, attr, None)
        if v is not None:
            setattr(cfg, attr, v)
    # tolerate namespaces that do not define the training-only flags
    if getattr(args, "no_amp", False):
        cfg.amp = False
    anchor = getattr(args, "anchor_year", None)
    if anchor is not None:
        cfg.anchor_year = anchor
    errs = cfg.validate()
    if errs:
        raise SystemExit("Configuration errors:\n  - " + "\n  - ".join(errs))
    return cfg


# ---------------------------------------------------------------------------
# Raster manifest
# ---------------------------------------------------------------------------
def load_manifest(cfg: RunConfig) -> Dict[str, object]:
    path = Path(cfg.raster_manifest) if cfg.raster_manifest else RASTER_MANIFEST
    if not path.exists():
        raise SystemExit(
            f"Raster manifest not found: {path}\n"
            "Create it first:\n"
            "  python src/prepare_training_data.py --autodetect --data-root <folder with your GeoTIFFs>\n"
            "then confirm/edit the produced manifest against FINAL_DATASET_AUDIT.md."
        )
    return load_json(path)


def resolve_band_paths(
    manifest: Dict[str, object], years: Sequence[int], bands: Sequence[str]
) -> Dict[int, Dict[str, str]]:
    years_obj = manifest.get("bands", manifest.get("years", {}))
    out: Dict[int, Dict[str, str]] = {}
    problems: List[str] = []
    for y in years:
        entry = years_obj.get(str(y)) if isinstance(years_obj, dict) else None
        if not isinstance(entry, dict):
            problems.append(f"year {y}: no entry in the manifest")
            continue
        band_paths: Dict[str, str] = {}
        for b in bands:
            e = entry.get(b)
            p = e.get("path") if isinstance(e, dict) else e
            if not p:
                problems.append(f"year {y}: band '{b}' missing")
                continue
            if not Path(p).exists():
                problems.append(f"year {y}: band '{b}' path does not exist: {p}")
                continue
            band_paths[b] = str(p)
        out[int(y)] = band_paths
    if problems:
        raise SystemExit(
            "Cannot build the input channel stack. Missing raster data:\n  - "
            + "\n  - ".join(problems)
            + "\n\nNothing was trained. Fix the manifest (results/dataset/raster_manifest.json) "
              "so every required band for every year points at a real GeoTIFF."
        )
    return out


def reference_grids(band_paths: Dict[int, Dict[str, str]]) -> Dict[int, RasterGrid]:
    return {y: read_grid_meta(next(iter(p.values()))) for y, p in band_paths.items() if p}


# ---------------------------------------------------------------------------
# Batch / loaders
# ---------------------------------------------------------------------------
def _subset(records, split: Optional[str] = None, years: Optional[Sequence[int]] = None):
    df = records
    if split is not None:
        df = df[df["split"] == split]
    if years is not None:
        df = df[df["target_year"].isin(list(years))]
    return df.reset_index(drop=True)


def protocol_name(args, cfg: RunConfig) -> str:
    if args.protocol == "temporal":
        ty = "_".join(str(y) for y in (args.train_years or []))
        return f"train{ty}_test{args.test_year}"
    y = args.anchor_year if args.anchor_year is not None else cfg.anchor_year
    return f"same_year_{y}_spatial"


def build_data(
    cfg: RunConfig,
    records,
    band_paths: Dict[int, Dict[str, str]],
    args,
    frame_selection: str,
    include_background: bool,
    log=print,
) -> Dict[str, object]:
    """Create datasets + loaders for one protocol. Returns a bundle dict."""
    if args.protocol == "temporal":
        if not args.train_years or args.test_year is None:
            raise SystemExit("--protocol temporal requires --train-years and --test-year")
        train_years = list(args.train_years)
        test_year = int(args.test_year)
        tr = _subset(records, "train", train_years)
        va = _subset(records, "val", train_years)
        te = _subset(records, None, [test_year])
        overlap = set(tr["loc_id"]) & set(te["loc_id"]) if len(tr) and len(te) else set()
        log(f"[protocol] temporal: train on {train_years}, test on {test_year}")
        log(f"[protocol] WARNING: {len(overlap)} ground locations appear in BOTH the "
            "training years and the test year. This is the intended future-year "
            "transfer protocol, but it is NOT a spatially independent test; report "
            "it separately from the spatial protocol.")
    else:
        anchor = args.anchor_year if args.anchor_year is not None else cfg.anchor_year
        tr = _subset(records, "train", [anchor])
        va = _subset(records, "val", [anchor])
        te = _subset(records, "test", [anchor])
        log(f"[protocol] spatial: anchor year {anchor}, blocks {cfg.patch_size * cfg.spatial_block_multiplier}px")

    log(f"[data] records -> train {len(tr)}, val {len(va)}, test {len(te)}")
    if len(tr) == 0:
        raise SystemExit("No training records for this protocol. Check the patch index and years.")
    if len(va) == 0:
        log("[data] WARNING: no validation records; falling back to a slice of train")
        va = tr.sample(n=min(500, len(tr)), random_state=cfg.seed).reset_index(drop=True)
    if args.limit_train:
        tr = tr.sample(n=min(args.limit_train, len(tr)), random_state=cfg.seed).reset_index(drop=True)

    mean, std = compute_channel_stats(
        tr, band_paths, cfg.input_bands, cfg.patch_size,
        n_samples=min(400, len(tr)), seed=cfg.seed,
    )
    log(f"[stats] channel mean={[round(m, 3) for m in mean]}")
    log(f"[stats] channel std ={[round(s, 3) for s in std]}")

    ds_kwargs = dict(
        band_paths=band_paths,
        input_bands=cfg.input_bands,
        patch_size=cfg.patch_size,
        include_background=include_background,
        band_scale=cfg.band_scale or {},
        band_offset=cfg.band_offset or {},
        mean=mean, std=std, normalize=True,
        max_nan_fraction=cfg.max_nan_fraction,
        max_frames=cfg.temporal_frames,
        years=cfg.years,
        frame_selection=frame_selection,
    )
    train_ds = SafeDataset(LULCPatchDataset(tr, **ds_kwargs))
    val_ds = SafeDataset(LULCPatchDataset(va, **ds_kwargs))
    test_ds = SafeDataset(LULCPatchDataset(te, **ds_kwargs)) if len(te) else None

    bs = cfg.batch_size
    train_loader = make_loader(train_ds, bs, True, cfg.num_workers)
    val_loader = make_loader(val_ds, max(bs, 8), False, cfg.num_workers)
    test_loader = make_loader(test_ds, max(bs, 8), False, cfg.num_workers) if test_ds else None
    return {
        "train_loader": train_loader, "val_loader": val_loader, "test_loader": test_loader,
        "train_records": tr, "val_records": va, "test_records": te,
        "mean": mean, "std": std,
        "datasets": {"train": train_ds, "val": val_ds, "test": test_ds},
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, device, class_names, include_background) -> Dict[str, object]:
    from .trainer import run_epoch
    import torch.nn as nn
    model.eval()
    res = run_epoch(model, loader, nn.CrossEntropyLoss(), device)
    if res["empty"]:
        return {"error": "no usable samples in this split"}
    m = compute_metrics(res["y_true"], res["y_pred"], class_names, include_background)
    m["loss"] = res["loss"]
    return m


def collect_predictions(model, loader, device) -> Dict[str, np.ndarray]:
    from .trainer import accepts_kwarg
    model.eval()
    use_yf = accepts_kwarg(model, "year_frac")
    loc, year, label_id, pred, prob = [], [], [], [], []
    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue
            image = batch["image"].to(device)
            mask = batch["temporal_mask"].to(device)
            if use_yf and "year_frac" in batch:
                logits = model(image, mask, year_frac=batch["year_frac"].to(device))
            else:
                logits = model(image, mask)
            p = logits.float().softmax(dim=1).cpu().numpy()
            pred.append(p.argmax(axis=1))
            prob.append(p.max(axis=1))
            loc.append(batch["loc_id"].numpy())
            year.append(batch["target_year"].numpy())
            label_id.append(batch["label_id"].numpy())
    if not pred:
        return {}
    return {
        "loc_id": np.concatenate(loc), "target_year": np.concatenate(year),
        "label_id": np.concatenate(label_id), "pred_index": np.concatenate(pred),
        "confidence": np.concatenate(prob),
    }


# ---------------------------------------------------------------------------
# Smoke test (no dataset required)
# ---------------------------------------------------------------------------
def smoke_test(build_fn: Callable, cfg: RunConfig, args, model_key: str) -> int:
    """Build the model, run one forward + backward on random tensors."""
    set_seed(cfg.seed)
    device = pick_device(args.device)
    include_background = cfg.include_background
    nc = n_classes(include_background)
    in_chans = len(cfg.input_bands)
    frames = 1 if args.__dict__.get("single_temporal") else cfg.temporal_frames

    print(f"[smoke] device={device}  torch={torch.__version__}")
    print(f"[smoke] {model_key}: in_chans={in_chans}, frames={frames}, classes={nc}, "
          f"patch={cfg.patch_size}")
    model = build_fn(cfg, nc, in_chans, pretrained=not args.no_pretrained).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[smoke] parameters: {n_par/1e6:.3f} M total, {n_tr/1e6:.3f} M trainable")

    image = torch.randn(2, frames, in_chans, cfg.patch_size, cfg.patch_size, device=device)
    mask = torch.ones(2, frames, device=device)
    if frames >= 2:
        mask[1, -1] = 0.0  # exercise the missing-frame path
    target = torch.randint(0, nc, (2,), device=device)

    model.train()
    logits = model(image, mask)
    loss = torch.nn.functional.cross_entropy(logits, target)
    loss.backward()
    print(f"[smoke] forward+backward OK: logits={tuple(logits.shape)} loss={loss.item():.4f}")

    timing = measure_inference(model, device,
                               image_shape=(1, frames, in_chans, cfg.patch_size, cfg.patch_size))
    print(f"[smoke] inference {timing['latency_ms_per_patch']:.1f} ms/patch "
          f"({timing['throughput_patches_per_s']:.1f} patches/s)")
    print("[smoke] PASS")
    return 0


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------
def train_and_evaluate(
    model_key: str,
    build_fn: Callable,
    cfg: RunConfig,
    args,
    frame_selection: str,
    supports_year_frac: bool = False,
) -> Dict[str, object]:
    ensure_dirs()
    set_seed(cfg.seed)
    device = pick_device(args.device)
    include_background = cfg.include_background
    nc = n_classes(include_background)
    class_names = list(index_to_name(include_background).values())

    dev = device_report()
    print("[env] " + json.dumps(dev))
    if device.type == "cuda":
        gb = dev["gpu_total_memory_gb"]
        rec = suggest_batch_size(gb, cfg.patch_size, len(cfg.input_bands))
        print(f"[env] {device} with {gb} GB VRAM -> suggested batch size <= {rec}")
        if cfg.batch_size > rec:
            print(f"[env] WARNING: batch_size {cfg.batch_size} may exceed VRAM "
                  f"(heuristic {rec}); consider --batch-size {rec}")
    else:
        print("[env] No CUDA device: training will run on CPU. Expect very slow "
              "epochs at patch 224. Use --smoke-test to verify code without data.")

    # ---- model-specific band requirements --------------------------------
    bands = list(cfg.input_bands)
    if model_key == "prithvi":
        from models.prithvi.model import PRITHVI_BANDS, verify_prithvi_compatibility
        check = verify_prithvi_compatibility(bands)
        if not check["compatible"]:
            raise SystemExit(
                "Prithvi-EO 2.0 is NOT compatible with the configured channels.\n"
                f"  required: {check['required_bands']}\n"
                f"  available: {check['available_bands']}\n"
                f"  missing:   {check['missing_required_bands']}\n"
                "Fix cfg.input_bands (or the raster manifest) so the 6 HLS-order "
                "bands exist. The Thermal band cannot be used as a substitute and "
                "no other model will be silently used instead."
            )
        bands = list(PRITHVI_BANDS)
        print(f"[bands] Prithvi band order enforced: {bands}")

    band_paths = resolve_band_paths(load_manifest(cfg), cfg.years, bands)
    records = load_records(PATCH_INDEX_JSONL)
    if args.protocol == "spatial":
        anchor = args.anchor_year if args.anchor_year is not None else cfg.anchor_year
        records = records[records["target_year"] == anchor].reset_index(drop=True)

    pname = protocol_name(args, cfg)
    out_dir = RESULTS_DIR / model_key

    bundle = build_data(cfg, records, band_paths, args, frame_selection, include_background)

    print(f"[model] building {model_key} "
          f"(pretrained={not args.no_pretrained})")
    model = build_fn(cfg, nc, len(bands), pretrained=not args.no_pretrained,
                     band_names=bands).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[model] {n_par/1e6:.3f} M parameters; spec={json.dumps(model.input_spec, default=str)}")

    from .trainer import compute_class_weights
    weights = None
    if cfg.class_weighted_loss:
        weights = compute_class_weights(bundle["train_records"], include_background)
        print(f"[loss] class weights = {weights.tolist() if weights is not None else None}")

    t0 = time.time()
    result = fit(
        model, bundle["train_loader"], bundle["val_loader"], out_dir,
        epochs=cfg.epochs, lr=cfg.lr, weight_decay=cfg.weight_decay,
        warmup_epochs=cfg.warmup_epochs, scheduler=cfg.scheduler,
        label_smoothing=cfg.label_smoothing, class_weights=weights, device=device,
        patience=cfg.patience, grad_clip=cfg.grad_clip, amp=cfg.amp,
    )
    train_seconds = time.time() - t0

    # ---- best checkpoint -> final metrics --------------------------------
    ckpt = torch.load(result["best_checkpoint"], map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    print(f"[eval] loaded best checkpoint from epoch {ckpt['epoch']} "
          f"({ckpt['monitor']}={ckpt['score']:.4f})")

    timing = measure_inference(
        model, device,
        image_shape=(1, cfg.temporal_frames if model_key in ("mts", "prithvi") else 1,
                     len(bands), cfg.patch_size, cfg.patch_size),
    )
    print(f"[cost] {timing['latency_ms_per_patch']:.1f} ms/patch, "
          f"{timing['throughput_patches_per_s']:.1f} patches/s, "
          f"peak {timing['peak_gpu_gb']:.2f} GB")

    report: Dict[str, object] = {
        "model_key": model_key,
        "model_name": model.input_spec.get("model", model_key),
        "protocol": pname,
        "protocol_kind": args.protocol,
        "input_spec": model.input_spec,
        "n_parameters": int(n_par),
        "n_parameters_M": round(n_par / 1e6, 4),
        "train_seconds": round(train_seconds, 1),
        "inference": timing,
        "peak_gpu_gb_train": result.get("peak_gpu_gb"),
        "environment": dev,
        "config": {
            "patch_size": cfg.patch_size, "input_bands": bands,
            "epochs": cfg.epochs, "batch_size": cfg.batch_size, "lr": cfg.lr,
            "seed": cfg.seed, "amp": cfg.amp,
            "class_weighted_loss": cfg.class_weighted_loss,
            "frame_selection": frame_selection,
        },
        "n_records": {
            "train": len(bundle["train_records"]),
            "val": len(bundle["val_records"]),
            "test": len(bundle["test_records"]),
        },
        "splits": {},
    }

    for split_name, loader in (("val", bundle["val_loader"]), ("test", bundle["test_loader"])):
        if loader is None:
            continue
        m = evaluate(model, loader, device, class_names, include_background)
        skipped = getattr(bundle["datasets"].get(split_name), "skipped", 0)
        m["skipped_samples"] = int(skipped)
        report["splits"][split_name] = m
        if "error" not in m:
            print(f"\n=== {split_name.upper()} ({pname}) ===\n{format_metrics_table(m)}")
            plot_confusion_matrix(
                m["confusion_matrix"], class_names,
                out_dir / f"confusion_matrix_{pname}_{split_name}.png",
                f"{model_key} - {split_name} - {pname}",
            )
            preds = collect_predictions(model, loader, device)
            np.savez_compressed(out_dir / f"predictions_{pname}_{split_name}.npz", **preds)

    plot_training_history(result["history"], out_dir / f"training_curves_{pname}.png",
                          f"{model_key} - {pname}")
    save_json(report, out_dir / f"metrics_{pname}.json")
    print(f"\n[done] results written to {rel(out_dir)}")
    return report
