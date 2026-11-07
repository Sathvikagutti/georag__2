"""Metrics: overall accuracy, macro/weighted P/R/F1, kappa, per-class report."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np


def _sklearn_ok() -> bool:
    try:
        import sklearn  # noqa: F401
        return True
    except Exception:
        return False


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n: int) -> np.ndarray:
    cm = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(y_true.astype(int), y_pred.astype(int)):
        if 0 <= t < n and 0 <= p < n:
            cm[t, p] += 1
    return cm


def per_class_prf(cm: np.ndarray) -> Dict[str, np.ndarray]:
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)     # true occurrences
    predicted = cm.sum(axis=0).astype(np.float64)   # predicted occurrences
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        recall = np.where(support > 0, tp / support, 0.0)
        f1 = np.where((precision + recall) > 0,
                      2 * precision * recall / (precision + recall), 0.0)
    return {"precision": precision, "recall": recall, "f1": f1, "support": support}


def kappa(cm: np.ndarray) -> float:
    n = cm.sum()
    if n == 0:
        return float("nan")
    po = np.trace(cm) / n
    pe = float((cm.sum(axis=0) * cm.sum(axis=1)).sum()) / (n * n)
    if abs(1.0 - pe) < 1e-12:
        return float("nan")
    return float((po - pe) / (1.0 - pe))


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: List[str],
    include_background: bool = False,
) -> Dict[str, object]:
    """Full metric bundle. Macro averages skip classes with no support."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    n = len(class_names)
    cm = confusion_matrix(yt, yp, n)
    pc = per_class_prf(cm)

    present = pc["support"] > 0
    if present.any():
        macro_p = float(pc["precision"][present].mean())
        macro_r = float(pc["recall"][present].mean())
        macro_f1 = float(pc["f1"][present].mean())
    else:
        macro_p = macro_r = macro_f1 = float("nan")

    weights = pc["support"] / max(pc["support"].sum(), 1.0)
    weighted_f1 = float((pc["f1"] * weights).sum())

    oa = float(np.trace(cm) / cm.sum()) if cm.sum() else float("nan")

    metrics: Dict[str, object] = {
        "n_samples": int(cm.sum()),
        "overall_accuracy": oa,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "cohens_kappa": kappa(cm),
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
        "per_class": {
            name: {
                "precision": float(pc["precision"][i]),
                "recall": float(pc["recall"][i]),
                "f1": float(pc["f1"][i]),
                "support": int(pc["support"][i]),
            }
            for i, name in enumerate(class_names)
        },
        "include_background": include_background,
    }

    if _sklearn_ok():
        from sklearn.metrics import classification_report, cohen_kappa_score, f1_score
        metrics["sklearn_verify"] = {
            "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(yt, yp, average="weighted", zero_division=0)),
            "cohens_kappa": float(cohen_kappa_score(yt, yp)),
            "report": classification_report(
                yt, yp, labels=list(range(n)), target_names=class_names,
                zero_division=0, output_dict=True,
            ),
        }
    return metrics


def format_metrics_table(metrics: Dict[str, object]) -> str:
    rows = [
        ("Overall accuracy", f"{metrics['overall_accuracy']:.4f}"),
        ("Macro precision", f"{metrics['macro_precision']:.4f}"),
        ("Macro recall", f"{metrics['macro_recall']:.4f}"),
        ("Macro F1", f"{metrics['macro_f1']:.4f}"),
        ("Weighted F1", f"{metrics['weighted_f1']:.4f}"),
        ("Cohen's kappa", f"{metrics['cohens_kappa']:.4f}"),
        ("N samples", f"{metrics['n_samples']}"),
    ]
    width = max(len(k) for k, _ in rows) + 2
    lines = [f"{k.ljust(width)}{v}" for k, v in rows]
    lines.append("")
    per = metrics["per_class"]  # type: ignore[index]
    lines.append(f"{'class'.ljust(16)}{'P':>8}{'R':>8}{'F1':>8}{'support':>10}")
    for name, d in per.items():
        lines.append(
            f"{name.ljust(16)}{d['precision']:>8.4f}{d['recall']:>8.4f}"
            f"{d['f1']:>8.4f}{d['support']:>10d}"
        )
    return "\n".join(lines)
