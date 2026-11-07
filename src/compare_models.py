#!/usr/bin/env python
"""PHASE 10c - compare the four transformers, and optionally your RF/XGBoost baselines.

Builds ``results/model_comparison.csv`` from the evaluation JSONs (never from
training accuracy), plots the comparisons, and writes the report section.

Your existing Random Forest / XGBoost results are READ ONLY if you pass
``--baselines``; nothing is overwritten.

Commands
--------
    python src/compare_models.py
    python src/compare_models.py --protocol spatial --anchor-year 2015
    python src/compare_models.py --baselines results/rf_xgb_baseline.csv
    python src/compare_models.py --write-report

Baseline CSV expectations (any of these column names work):
    model / model_name, and any of
    overall_accuracy / oa, macro_f1, weighted_f1, cohens_kappa
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from georag.paths import REPORTS_DIR, RESULTS_DIR, bootstrap_import_path, ensure_dirs, rel  # noqa: E402

bootstrap_import_path()

from georag.config import RunConfig  # noqa: E402
from georag.paths import MODEL_DISPLAY  # noqa: E402
from georag.plotting import plot_model_comparison  # noqa: E402

METRIC_COLS = ["n_samples", "overall_accuracy", "macro_precision", "macro_recall",
               "macro_f1", "weighted_f1", "cohens_kappa", "n_parameters",
               "n_parameters_M", "latency_ms_per_patch", "throughput_patches_per_s",
               "peak_gpu_gb_inference", "skipped_samples"]


def find_evaluations(results_dir: Path, protocol: Optional[str],
                     split: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for key_dir in sorted(results_dir.iterdir()):
        if not key_dir.is_dir():
            continue
        for f in sorted(key_dir.glob(f"evaluation_*_{split}*.json")):
            if protocol and protocol not in f.name:
                continue
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            rows.append(d)
    return rows


def to_row(d: Dict[str, object]) -> Dict[str, object]:
    cost = d.get("cost", {}) or {}
    key = str(d.get("model_key", "unknown"))
    return {
        "model": key,
        "model_name": MODEL_DISPLAY.get(key, key),
        "display": MODEL_DISPLAY.get(key, key),
        "protocol": d.get("protocol"),
        "split": d.get("split"),
        "n_samples": d.get("n_samples"),
        "overall_accuracy": d.get("overall_accuracy"),
        "macro_precision": d.get("macro_precision"),
        "macro_recall": d.get("macro_recall"),
        "macro_f1": d.get("macro_f1"),
        "weighted_f1": d.get("weighted_f1"),
        "cohens_kappa": d.get("cohens_kappa"),
        "n_parameters": d.get("n_parameters"),
        "n_parameters_M": round((d.get("n_parameters") or 0) / 1e6, 4),
        "latency_ms_per_patch": round(cost.get("latency_ms_per_patch", float("nan")), 3),
        "throughput_patches_per_s": round(cost.get("throughput_patches_per_s", float("nan")), 2),
        "peak_gpu_gb_inference": round(cost.get("peak_gpu_gb", 0.0), 3),
        "skipped_samples": d.get("skipped_samples"),
        "per_class": json.dumps(d.get("per_class", {})),
    }


def merge_baselines(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    base = pd.read_csv(path)
    alias = {
        "model": ["model", "model_name", "name", "classifier"],
        "overall_accuracy": ["overall_accuracy", "oa", "accuracy", "overall_acc"],
        "macro_f1": ["macro_f1", "f1_macro", "macroF1"],
        "weighted_f1": ["weighted_f1", "f1_weighted"],
        "cohens_kappa": ["cohens_kappa", "kappa"],
    }
    rename = {}
    for target, options in alias.items():
        for o in options:
            if o in base.columns:
                rename[o] = target
                break
    base = base.rename(columns=rename)
    if "model" not in base.columns:
        print(f"[baselines] {path} has no recognisable model column; ignored")
        return df
    keep = [c for c in ("model", "overall_accuracy", "macro_f1", "weighted_f1",
                        "cohens_kappa") if c in base.columns]
    base = base[keep].copy()
    base["model_name"] = base["model"]
    base["display"] = base["model"]
    base["source"] = "existing baseline (read, not modified)"
    base["n_parameters"] = None
    base = base.rename(columns={"model": "baseline_model"})
    base["model"] = base["baseline_model"]
    df["source"] = "this work"
    cols = ["model", "model_name", "display", "overall_accuracy", "macro_f1",
            "weighted_f1", "cohens_kappa", "source"]
    both = pd.concat([df[[c for c in cols if c in df.columns]],
                      base[[c for c in cols if c in base.columns]]],
                     ignore_index=True)
    print(f"[baselines] merged {len(base)} row(s) from {rel(path)}")
    return both


def markdown_table(df: pd.DataFrame) -> str:
    cols = ["display", "n_samples", "overall_accuracy", "macro_precision", "macro_recall",
            "macro_f1", "weighted_f1", "cohens_kappa", "n_parameters_M",
            "latency_ms_per_patch", "peak_gpu_gb_inference"]
    cols = [c for c in cols if c in df.columns]
    head = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    lines = [head, sep]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r.get(c)
            if v is None or (isinstance(v, float) and pd.isna(v)):
                cells.append("-")
            elif isinstance(v, float):
                cells.append(f"{v:.4f}")
            elif c == "n_parameters_M":
                cells.append(f"{v:.3f}" if v else "-")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/georag.json")
    ap.add_argument("--protocol", default=None,
                    help="only include evaluation files whose name contains this string")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--baselines", default=None,
                    help="CSV with your existing RF/XGBoost metrics (read-only)")
    ap.add_argument("--write-report", action="store_true")
    args = ap.parse_args()

    ensure_dirs()
    rows = find_evaluations(RESULTS_DIR, args.protocol, args.split)
    if not rows:
        print("No evaluation JSONs found. Run src/evaluate_models.py first.")
        return 1

    df = pd.DataFrame([to_row(d) for d in rows])
    df = df.sort_values("macro_f1", ascending=False)

    comparison_path = RESULTS_DIR / "model_comparison.csv"
    df[[c for c in METRIC_COLS + ["model", "model_name", "protocol", "split", "per_class"]
        if c in df.columns]].to_csv(comparison_path, index=False)
    print(f"[write] {rel(comparison_path)}")
    print(df[["model", "n_samples", "overall_accuracy", "macro_f1",
              "weighted_f1", "cohens_kappa", "n_parameters_M",
              "latency_ms_per_patch"]].to_string(index=False))

    for metric in ("overall_accuracy", "macro_f1", "cohens_kappa"):
        if metric in df.columns:
            plot_model_comparison(df, RESULTS_DIR / f"comparison_{metric}.png",
                                  metric=metric)
            print(f"[plot] results/comparison_{metric}.png")

    merged = df
    if args.baselines:
        merged = merge_baselines(df.copy(), Path(args.baselines))
        merged.to_csv(RESULTS_DIR / "model_comparison_with_baselines.csv", index=False)
        print(f"[write] results/model_comparison_with_baselines.csv")
        print(merged[["model", "overall_accuracy", "macro_f1", "source"]].to_string(index=False))

    if args.write_report:
        out = REPORTS_DIR / "model_comparison_report.md"
        with open(out, "w", encoding="utf-8") as fh:
            fh.write("# GeoRAG - Advanced Model Comparison\n\n")
            fh.write(f"Split: `{args.split}`. Protocol filter: `{args.protocol}`. "
                     "Metrics are recomputed on the same held-out split by "
                     "`src/evaluate_models.py`; training accuracy is never used.\n\n")
            fh.write(markdown_table(merged))
            fh.write("\n\n## Per-class metrics\n\n")
            for _, r in df.iterrows():
                fh.write(f"### {r['model_name']}\n\n")
                try:
                    per = json.loads(r["per_class"])
                except Exception:
                    per = {}
                if per:
                    fh.write("| class | precision | recall | F1 | support |\n|---|---|---|---|---|\n")
                    for name, d in per.items():
                        fh.write(f"| {name} | {d['precision']:.4f} | {d['recall']:.4f} | "
                                 f"{d['f1']:.4f} | {d['support']} |\n")
                fh.write("\n")
            fh.write("\n## Caveats\n\n"
                     "- Class labels are the project-owner-approved working convention and "
                     "have not been independently validated against ground truth.\n"
                     "- Input rasters lack complete calibration and QA/cloud-mask provenance "
                     "per the dataset audit; absolute accuracies are indicative, not audited.\n"
                     "- Temporal protocols reuse locations across years by design, so they are "
                     "not spatially independent tests.\n")
        print(f"[write] {rel(out)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
