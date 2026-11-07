#!/usr/bin/env python
"""PHASE 1 / PHASE 2 - inspect the dataset and every uploaded document.

Reads, in full:
  * Training_Samples_Vijayawada_AOI.csv   (schema, distributions, feature values)
  * CORRECTIONS_REQUIRED.md
  * DATASET_BEFORE_AFTER_COMPARISON.csv
  * FINAL_DATASET_AUDIT.md
  * FINAL_DATASET_STATUS.md

and prints an evidence-based report, then writes
``reports/dataset_preparation_report.md``.

This script NEVER modifies an input file and NEVER invents a value. When a file is
absent it says so explicitly instead of assuming its contents.

Usage
-----
    python src/inspect_training_data.py
    python src/inspect_training_data.py --csv path/to/Training_Samples_Vijayawada_AOI.csv
    python src/inspect_training_data.py --docs-dir path/to/documents
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from georag.config import CLASS_MAP, INDEX_BANDS, LULC_CLASS_IDS, SPECTRAL_BANDS
from georag.data import audit_samples, load_samples
from georag.paths import PROJECT_ROOT, REPORTS_DIR, bootstrap_import_path, ensure_dirs, rel

bootstrap_import_path()

DOC_FILES = [
    "CORRECTIONS_REQUIRED.md",
    "DATASET_BEFORE_AFTER_COMPARISON.csv",
    "FINAL_DATASET_AUDIT.md",
    "FINAL_DATASET_STATUS.md",
    "Training_Samples_Vijayawada_AOI.csv",
]


def find_file(name: str, search_roots: List[Path]) -> Optional[Path]:
    for root in search_roots:
        if not root.exists():
            continue
        direct = root / name
        if direct.is_file():
            return direct
        for p in root.rglob(name):
            if p.is_file():
                return p
    return None


def read_document(path: Path) -> Dict[str, object]:
    """Read a markdown/text document completely and record what it says."""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    headings = [ln.strip() for ln in lines if ln.strip().startswith("#")]
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "lines": len(lines),
        "characters": len(text),
        "headings": headings[:60],
        "text": text,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=None, help="path to Training_Samples_Vijayawada_AOI.csv")
    ap.add_argument("--docs-dir", default=None, help="folder holding the uploaded documents")
    ap.add_argument("--search", nargs="*", default=None,
                    help="extra folders to search (default: project root)")
    ap.add_argument("--write-report", action="store_true", default=True)
    args = ap.parse_args()

    roots: List[Path] = [Path(args.docs_dir)] if args.docs_dir else []
    roots += [Path(p) for p in (args.search or [])]
    roots.append(PROJECT_ROOT)

    print("=" * 78)
    print("PHASE 1 - uploaded document inspection")
    print("=" * 78)

    found: Dict[str, Path] = {}
    missing: List[str] = []
    for name in DOC_FILES:
        p = Path(args.csv) if (name.startswith("Training_") and args.csv) else find_file(name, roots)
        if p and p.is_file():
            found[name] = p
            print(f"  [OK]      {name}  ->  {rel(p)}  ({p.stat().st_size:,} bytes)")
        else:
            missing.append(name)
            print(f"  [MISSING] {name}")

    if missing:
        print()
        print("!" * 78)
        print("BLOCKING: the following required inputs are not in the project folder:")
        for m in missing:
            print(f"  - {m}")
        print()
        print(f"Searched: {[str(r) for r in roots]}")
        print("Place the files in the project root (or pass --csv/--docs-dir) and re-run.")
        print("Nothing downstream can be verified, prepared or trained until they exist.")
        print("!" * 78)

    docs: Dict[str, Dict[str, object]] = {}
    for name, path in found.items():
        if name.lower().endswith(".md"):
            d = read_document(path)
            docs[name] = d
            print(f"\n--- {name} ({d['lines']} lines) ---")
            for h in d["headings"]:
                print("   " + h)
        elif name.endswith("COMPARISON.csv"):
            import pandas as pd
            df = pd.read_csv(path)
            docs[name] = {"path": str(path), "shape": list(df.shape),
                          "columns": list(df.columns),
                          "preview": df.head(20).to_string()}
            print(f"\n--- {name} ---")
            print(f"   shape={df.shape}  columns={list(df.columns)}")
            print(df.head(20).to_string())

    audit: Dict[str, object] = {}
    if "Training_Samples_Vijayawada_AOI.csv" in found:
        csv_path = found["Training_Samples_Vijayawada_AOI.csv"]
        print("\n" + "=" * 78)
        print("PHASE 2 - sample CSV inspection")
        print("=" * 78)
        df = load_samples(csv_path)
        audit = audit_samples(df)
        print(json.dumps(audit, indent=2, default=str))

        errors: List[str] = []
        print("\n--- checks ---")
        if audit["unknown_class_ids"]:
            print(f"  [FAIL] class ids outside the approved codebook: {audit['unknown_class_ids']}")
        else:
            print(f"  [OK]   all class ids are within the approved codebook 0-4")
        if audit["class_name_conflicts"]:
            print(f"  [WARN] class_id <-> class_name inconsistencies: {audit['class_name_conflicts']}")
        else:
            print("  [OK]   class_id maps consistently to one class_name")
        if audit["duplicate_year_row_col"]:
            print(f"  [WARN] {audit['duplicate_year_row_col']} duplicate (year,row,col) rows")
        else:
            print("  [OK]   no duplicate (year,row,col) rows")
        for b, s in audit["feature_stats"].items():
            if s["nan"]:
                print(f"  [WARN] {b}: {s['nan']} NaN values")
            if s["constant"]:
                print(f"  [FAIL] {b}: constant column, carries no information")
        print("\n  class distribution by year:")
        for y, d in audit["class_by_year"].items():
            total = sum(d.values())
            parts = ", ".join(f"{CLASS_MAP.get(c, c)}={v:,} ({v/total:.1%})"
                              for c, v in sorted(d.items()))
            print(f"    {y}: n={total:,}  {parts}")
        print("\n  feature ranges (as stored in the CSV):")
        for b, s in audit["feature_stats"].items():
            print(f"    {b}: min={s['min']}, max={s['max']}, mean={s['mean']}, finite={s['finite']}")

        print("\n  INPUT-SCHEMA FINDING (the core dataset problem):")
        print(f"    CSV feature columns      : NDVI, NDBI, NDWI  ({len(INDEX_BANDS)} channels)")
        print(f"    Landsat stack bands      : {', '.join(SPECTRAL_BANDS)}")
        print(f"    raster-derived channels  : {len(SPECTRAL_BANDS) + len(INDEX_BANDS)} "
              f"({len(SPECTRAL_BANDS)} spectral + {len(INDEX_BANDS)} index)")
        print("    => The CSV alone CANNOT feed a multispectral transformer. Training must")
        print("       read patches from the raster stacks; the CSV supplies LABELS and")
        print("       pixel coordinates only. See prepare_image_patches.py.")
        audit["errors"] = errors
    else:
        print("\n[!] No sample CSV found: dataset audit skipped.")

    if args.write_report:
        ensure_dirs()
        out = REPORTS_DIR / "dataset_preparation_report.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            fh.write("# GeoRAG - Dataset Preparation Report\n\n")
            fh.write("Generated by `src/inspect_training_data.py`. "
                     "Every number below is measured from the files listed; "
                     "nothing is estimated.\n\n")
            fh.write("## Input status\n\n| file | status | location |\n|---|---|---|\n")
            for name in DOC_FILES:
                if name in found:
                    fh.write(f"| `{name}` | found | `{rel(found[name])}` |\n")
                else:
                    fh.write(f"| `{name}` | **MISSING** | - |\n")
            fh.write("\n## Approved class codebook\n\n| id | name |\n|---|---|\n")
            for cid, name in CLASS_MAP.items():
                fh.write(f"| {cid} | {name} |\n")
            fh.write("\nThe four supervised LULC classes are "
                     f"{LULC_CLASS_IDS}. Class 0 is *not* a land-cover type.\n")
            if audit:
                fh.write("\n## Sample audit (measured)\n\n```json\n")
                fh.write(json.dumps(audit, indent=2, default=str))
                fh.write("\n```\n")
            else:
                fh.write("\n## Sample audit\n\nNot performed: no sample CSV was present.\n")
        print(f"\n[report] written to {rel(out)}")

    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
