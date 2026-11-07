"""Plotting helpers: training curves, confusion matrices, LULC maps, comparisons."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

from .config import CLASS_COLORS, CLASS_MAP

DPI = 160


def _save(fig, path: Path | str) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_training_history(history: List[Dict[str, object]], out_path: Path | str,
                          title: str) -> Optional[str]:
    if not history:
        return None
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))

    axes[0].plot(ep, [h["train_loss"] for h in history], label="train")
    axes[0].plot(ep, [h["val_loss"] for h in history], label="val")
    axes[0].set_title("Cross-entropy loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()

    axes[1].plot(ep, [h["train_acc"] for h in history], label="train")
    axes[1].plot(ep, [h["val_acc"] for h in history], label="val")
    axes[1].set_title("Overall accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].legend()

    f1 = [h.get("val_macro_f1") for h in history]
    f1 = [np.nan if v is None else v for v in f1]
    axes[2].plot(ep, f1, color="tab:green", label="val macro F1")
    axes[2].set_title("Validation macro F1")
    axes[2].set_xlabel("epoch")
    axes[2].legend()

    fig.suptitle(title)
    return _save(fig, out_path)


def plot_confusion_matrix(cm: Sequence[Sequence[int]], class_names: List[str],
                          out_path: Path | str, title: str,
                          normalize: bool = True) -> str:
    cm = np.asarray(cm, dtype=np.float64)
    if normalize:
        row = cm.sum(axis=1, keepdims=True)
        shown = np.divide(cm, np.where(row == 0, 1, row))
        fmt, label = ".2f", "row-normalised (recall)"
    else:
        shown, fmt, label = cm, "d", "counts"

    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalize else shown.max())
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=35, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Reference label")
    ax.set_title(f"{title}\n({label})")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = shown[i, j]
            ax.text(j, i, format(v, fmt), ha="center", va="center",
                    color="white" if v > (0.6 if normalize else shown.max() * 0.6) else "black",
                    fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    return _save(fig, out_path)


def lulc_colormap(include_background: bool = True):
    ids = sorted(CLASS_MAP) if include_background else [1, 2, 3, 4]
    colors = [CLASS_COLORS[i] for i in ids]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm([i - 0.5 for i in ids] + [ids[-1] + 0.5], cmap.N)
    return cmap, norm, ids


def plot_lulc_map(array: np.ndarray, out_path: Path | str, title: str,
                  include_background: bool = True,
                  class_fractions: Optional[Dict[str, float]] = None) -> str:
    cmap, norm, ids = lulc_colormap(include_background)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(array, cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)
    handles = [Patch(facecolor=CLASS_COLORS[i], label=f"{i} {CLASS_MAP[i]}" +
                     (f" ({class_fractions[CLASS_MAP[i]]:.1%})"
                      if class_fractions and CLASS_MAP[i] in class_fractions else ""))
               for i in ids]
    ax.legend(handles=handles, loc="lower right", fontsize=7, framealpha=0.85)
    return _save(fig, out_path)


def plot_transition_matrix(trans: np.ndarray, class_names: List[str],
                           out_path: Path | str, title: str) -> str:
    t = np.asarray(trans, dtype=np.float64)
    row = t.sum(axis=1, keepdims=True)
    frac = np.divide(t, np.where(row == 0, 1, row))
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(frac, cmap="magma_r", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=35, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("To (later year)")
    ax.set_ylabel("From (earlier year)")
    ax.set_title(title)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, f"{frac[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if frac[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, label="P(row class -> col class)")
    return _save(fig, out_path)


def plot_model_comparison(df, out_path: Path | str, metric: str = "macro_f1") -> str:
    fig, ax = plt.subplots(figsize=(9, 4.6))
    labels = list(df["model"])
    vals = list(df[metric])
    order = np.argsort(vals)[::-1]
    ax.bar([labels[i] for i in order], [vals[i] for i in order],
           color="#2b6cb0")
    ax.set_ylabel(metric.replace("_", " "))
    ax.set_title(f"Model comparison - {metric}")
    ax.set_ylim(0, 1.02)
    for i, idx in enumerate(order):
        ax.text(i, vals[idx] + 0.01, f"{vals[idx]:.4f}", ha="center", fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    return _save(fig, out_path)
