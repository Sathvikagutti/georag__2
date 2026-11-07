#!/usr/bin/env python
"""PHASE 9 - evaluate every trained checkpoint on ONE common protocol.

Loads ``results/<model>/checkpoints/best.pt`` for each model that exists and
re-runs the identical evaluation, so the comparison table is not assembled from
numbers produced under different conditions.

Metrics per model: OA, macro P/R/F1, weighted F1, Cohen's kappa, per-class P/R/F1,
confusion matrix, parameter count, inference latency, throughput, peak GPU memory.

Commands
--------
    python src/evaluate_models.py --protocol spatial --anchor-year 2015
    python src/evaluate_models.py --protocol temporal --train-years 2015 --test-year 2025
    python src/evaluate_models.py --models swin_transformer mts

Outputs -> results/<model>/evaluation_<protocol>.json and results/model_comparison.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from georag.paths import RESULTS_DIR, bootstrap_import_path, ensure_dirs, rel  # noqa: E402

bootstrap_import_path()

from georag.config import index_to_name, n_classes  # noqa: E402
from georag.index_store import PATCH_INDEX_JSONL, load_records  # noqa: E402
from georag.metrics import format_metrics_table  # noqa: E402
from georag.plotting import plot_confusion_matrix  # noqa: E402
from georag.runner import (  # noqa: E402
    build_data,
    collect_predictions,
    evaluate,
    load_config,
    load_manifest,
    protocol_name,
    resolve_band_paths,
)
from georag.trainer import measure_inference, pick_device, set_seed  # noqa: E402

FRAME_SELECTION = {
    "swin_transformer": "target",
    "dla_lvit": "target",
    "mts": "upto_target",
    "prithvi": "upto_target",
}
TEMPORAL_FRAMES = {"mts": True, "prithvi": True}


def build(model_key: str, cfg, nc: int, ch: int, args):
    if model_key == "swin_transformer":
        from models.swin_transformer.model import build_model
        return build_model(cfg, nc, ch)
    if model_key == "mts":
        from models.mts.model import build_model
        return build_model(cfg, nc, ch)
    if model_key == "dla_lvit":
        from models.dla_lvit.model import build_model
        return build_model(cfg, nc, ch)
    if model_key == "prithvi":
        from models.prithvi.model import build_model
        return build_model(cfg, nc, ch, variant=args.prithvi_variant)
    raise ValueError(model_key)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/georag.json")
    ap.add_argument("--protocol", default="spatial", choices=["spatial", "temporal"])
    ap.add_argument("--train-years", nargs="*", type=int, default=None)
    ap.add_argument("--test-year", type=int, default=None)
    ap.add_argument("--anchor-year", type=int, default=None)
    ap.add_argument("--filter", default=None,
                    help="only reuse/collect files whose name contains this string")
    ap.add_argument("--models", nargs="*", default=None,
                    choices=list(FRAME_SELECTION))
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--prithvi-variant", default="300_tl")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    ensure_dirs()
    from georag.config import RunConfig
    cfg_path = Path(args.config)
    cfg = RunConfig.from_json(cfg_path) if cfg_path.exists() else RunConfig()
    if args.anchor_year is not None:
        cfg.anchor_year = args.anchor_year

    set_seed(cfg.seed)
    device = pick_device(args.device)
    include_background = cfg.include_background
    nc = n_classes(include_background)
    class_names = list(index_to_name(include_background).values())
    models = args.models or list(FRAME_SELECTION)

    # common data: built once, reused for every model
    manifest = load_manifest(cfg)
    records = load_records(PATCH_INDEX_JSONL)
    pname = protocol_name(args, cfg)
    print(f"[protocol] {pname}")

    rows: List[Dict[str, object]] = []
    for key in models:
        ckpt_path = RESULTS_DIR / key / "checkpoints" / "best.pt"
        if not ckpt_path.exists():
            print(f"[skip] {key}: no checkpoint at {rel(ckpt_path)}")
            continue

        bands = list(cfg.input_bands)
        if key == "prithvi":
            from models.prithvi.model import PRITHVI_BANDS
            bands = list(PRITHVI_BANDS)
        band_paths = resolve_band_paths(manifest, cfg.years, bands)

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        frame_sel = FRAME_SELECTION[key]
        recs = records
        if args.protocol == "spatial":
            anchor = args.anchor_year if args.anchor_year is not None else cfg.anchor_year
            recs = records[records["target_year"] == anchor].reset_index(drop=True)

        ns = argparse.Namespace(protocol=args.protocol, train_years=args.train_years,
                                test_year=args.test_year, anchor_year=args.anchor_year,
                                limit_train=None)
        bundle = build_data(cfg, recs, band_paths, ns, frame_sel, include_background,
                            log=lambda *a: None)
        loader = bundle["test_loader"] if args.split == "test" else bundle["val_loader"]
        if loader is None or len(loader.dataset) == 0:
            print(f"[skip] {key}: no records for split '{args.split}'")
            continue

        model = build(key, cfg, nc, len(bands), args).to(device)
        model.load_state_dict(ckpt["model_state"])
        n_par = sum(p.numel() for p in model.parameters())

        m = evaluate(model, loader, device, class_names, include_background)
        if "error" in m:
            print(f"[skip] {key}: {m['error']}")
            continue
        m["skipped_samples"] = int(getattr(bundle["datasets"][args.split], "skipped", 0))

        timing = measure_inference(
            model, device,
            image_shape=(1, cfg.temporal_frames if TEMPORAL_FRAMES.get(key) else 1,
                         len(bands), cfg.patch_size, cfg.patch_size),
        )
        m["cost"] = timing
        m["n_parameters"] = int(n_par)
        m["model_key"] = key
        m["protocol"] = pname
        m["split"] = args.split
        m["checkpoint_epoch"] = int(ckpt.get("epoch", -1))
        m["input_spec"] = ckpt.get("input_spec", {})

        out = RESULTS_DIR / key / f"evaluation_{pname}_{args.split}{args.tag}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(m, fh, indent=2, default=str)
        plot_confusion_matrix(
            m["confusion_matrix"], class_names,
            RESULTS_DIR / key / f"evaluation_cm_{pname}_{args.split}.png",
            f"{key} - {pname} - {args.split}",
        )
        print(f"\n=== {key} ({pname}, {args.split}) ===\n{format_metrics_table(m)}")
        print(f"params={n_par/1e6:.3f} M  latency={timing['latency_ms_per_patch']:.1f} ms/patch")

        rows.append({
            "model": key,
            "protocol": pname,
            "split": args.split,
            "n_samples": m["n_samples"],
            "overall_accuracy": m["overall_accuracy"],
            "macro_precision": m["macro_precision"],
            "macro_recall": m["macro_recall"],
            "macro_f1": m["macro_f1"],
            "weighted_f1": m["weighted_f1"],
            "cohens_kappa": m["cohens_kappa"],
            "n_parameters": int(n_par),
            "n_parameters_M": round(n_par / 1e6, 4),
            "latency_ms_per_patch": round(timing["latency_ms_per_patch"], 3),
            "throughput_patches_per_s": round(timing["throughput_patches_per_s"], 2),
            "peak_gpu_gb_inference": round(timing.get("peak_gpu_gb", 0.0), 3),
            "skipped_samples": m["skipped_samples"],
            "checkpoint_epoch": m["checkpoint_epoch"],
        })

    if not rows:
        print("\nNo models evaluated. Train at least one model first.")
        return 1

    out_csv = RESULTS_DIR / f"model_comparison{args.tag}.csv"
    df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    df.to_csv(out_csv, index=False)
    print(f"\n[eval] comparison table -> {rel(out_csv)}")
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
