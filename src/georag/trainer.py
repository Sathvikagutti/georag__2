"""Generic training engine shared by all four models.

Every model implements the same tiny interface::

    logits = model(image, temporal_mask)      # image (B,T,C,H,W) -> (B,n_classes)

which is what makes the four architectures comparable under one protocol.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int, deterministic: bool = False) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
    else:
        torch.backends.cudnn.benchmark = True


def pick_device(prefer: Optional[str] = None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_report() -> Dict[str, object]:
    info: Dict[str, object] = {
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "device_count": torch.cuda.device_count(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update({
            "gpu_name": props.name,
            "gpu_total_memory_gb": round(props.total_memory / 1024 ** 3, 2),
            "capability": f"{props.major}.{props.minor}",
            "bf16_supported": torch.cuda.is_bf16_supported(),
        })
    return info


def suggest_batch_size(total_memory_gb: float, patch_size: int, channels: int,
                       model_scale: float = 1.0) -> int:
    """Conservative batch-size heuristic from measured VRAM."""
    tokens = (patch_size / 16) ** 2
    per_sample_mb = tokens * channels * model_scale * 0.9
    budget_mb = total_memory_gb * 1024 * 0.6
    return int(max(2, min(64, budget_mb // max(per_sample_mb, 1.0))))


# ---------------------------------------------------------------------------
# Loss / optimiser / scheduler
# ---------------------------------------------------------------------------
def compute_class_weights(records, include_background: bool = False) -> Optional[torch.Tensor]:
    """Inverse-frequency weights from the TRAINING split only."""
    from .config import id_to_index
    id2idx = id_to_index(include_background)
    counts = np.zeros(len(id2idx), dtype=np.float64)
    for cid in records["label_id"]:
        cid = int(cid)
        if cid in id2idx:
            counts[id2idx[cid]] += 1
    if counts.sum() == 0:
        return None
    present = counts > 0
    w = np.zeros_like(counts)
    w[present] = counts.sum() / (present.sum() * counts[present])
    return torch.tensor(w, dtype=torch.float32)


def build_optimizer(model: nn.Module, lr: float, weight_decay: float):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or name.endswith(".bias") else decay).append(p)
    return AdamW(
        [{"params": decay, "weight_decay": weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
    )


def build_scheduler(optimizer, warmup_epochs: int, total_epochs: int, kind: str):
    warmup = max(1, warmup_epochs)

    def fn(epoch: int) -> float:
        if epoch < warmup:
            return (epoch + 1) / warmup
        progress = (epoch - warmup) / max(1, total_epochs - warmup)
        if kind == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        if kind == "linear":
            return max(0.0, 1.0 - progress)
        if kind == "constant":
            return 1.0
        raise ValueError(f"unknown scheduler '{kind}'")

    return LambdaLR(optimizer, fn)


# ---------------------------------------------------------------------------
# Epoch loops
# ---------------------------------------------------------------------------
def _to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def accepts_kwarg(model: nn.Module, name: str) -> bool:
    """True when ``model.forward`` explicitly declares ``name``."""
    import inspect
    try:
        return name in inspect.signature(model.forward).parameters
    except (TypeError, ValueError):  # pragma: no cover
        return False


def run_epoch(
    model: nn.Module,
    loader,
    criterion,
    device: torch.device,
    optimizer=None,
    scaler=None,
    grad_clip: float = 0.0,
    amp: bool = False,
) -> Dict[str, object]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    n_batches = 0
    n_samples = 0
    correct = 0
    y_true: List[np.ndarray] = []
    y_pred: List[np.ndarray] = []
    loc_ids: List[np.ndarray] = []

    amp_dtype = torch.float16
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
    use_year_frac = accepts_kwarg(model, "year_frac")

    for batch in loader:
        if batch is None:
            continue
        batch = _to_device(batch, device)
        image = batch["image"]
        mask = batch["temporal_mask"]
        labels = batch["label"]

        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                enabled=amp and device.type in ("cuda", "cpu")):
                if use_year_frac and "year_frac" in batch:
                    logits = model(image, mask, year_frac=batch["year_frac"])
                else:
                    logits = model(image, mask)
                loss = criterion(logits.float(), labels)

            if training:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    if grad_clip > 0:
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if grad_clip > 0:
                        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()

        with torch.no_grad():
            pred = logits.float().argmax(dim=1)
        correct += int((pred == labels).sum().item())
        n_samples += int(labels.numel())
        total_loss += float(loss.detach().float().item())
        n_batches += 1
        y_true.append(labels.detach().cpu().numpy())
        y_pred.append(pred.detach().cpu().numpy())
        loc_ids.append(batch["loc_id"].detach().cpu().numpy())

    empty = n_batches == 0
    return {
        "loss": float("nan") if empty else total_loss / n_batches,
        "accuracy": float("nan") if empty else correct / max(n_samples, 1),
        "n_samples": n_samples,
        "y_true": np.concatenate(y_true) if y_true else np.array([], dtype=int),
        "y_pred": np.concatenate(y_pred) if y_pred else np.array([], dtype=int),
        "loc_id": np.concatenate(loc_ids) if loc_ids else np.array([], dtype=int),
        "empty": empty,
    }


class EarlyStopper:
    def __init__(self, patience: int = 8, min_delta: float = 1e-4, mode: str = "max"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best = -np.inf if mode == "max" else np.inf
        self.bad_epochs = 0
        self.triggered = False

    def step(self, value: float) -> bool:
        """Return True when the value improved."""
        if not np.isfinite(value):
            self.bad_epochs += 1
            self.triggered = self.bad_epochs >= self.patience
            return False
        improved = (value > self.best + self.min_delta) if self.mode == "max" \
            else (value < self.best - self.min_delta)
        if improved:
            self.best = value
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
            self.triggered = self.bad_epochs >= self.patience
        return improved


# ---------------------------------------------------------------------------
# Full fit
# ---------------------------------------------------------------------------
def fit(
    model: nn.Module,
    train_loader,
    val_loader,
    out_dir: Path | str,
    epochs: int,
    lr: float,
    weight_decay: float,
    warmup_epochs: int,
    scheduler: str,
    label_smoothing: float,
    class_weights: Optional[torch.Tensor],
    device: torch.device,
    patience: int = 8,
    grad_clip: float = 1.0,
    amp: bool = True,
    monitor: str = "macro_f1",
    log_fn: Callable[[str], None] = print,
) -> Dict[str, object]:
    """Train with AMP, cosine warmup, early stopping and checkpointing."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoints").mkdir(exist_ok=True)

    weight = class_weights.to(device) if class_weights is not None else None
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)
    optimizer = build_optimizer(model, lr, weight_decay)
    sched = build_scheduler(optimizer, warmup_epochs, epochs, scheduler)
    use_amp = bool(amp and device.type in ("cuda", "cpu"))
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp and device.type == "cuda")

    stopper = EarlyStopper(patience=patience, mode="max")
    history: List[Dict[str, object]] = []
    best_score = -np.inf
    best_path = out_dir / "checkpoints" / "best.pt"

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, criterion, device, optimizer, scaler,
                       grad_clip, use_amp)
        va = run_epoch(model, val_loader, criterion, device, None, None, 0.0, use_amp)
        sched.step()
        dt = time.time() - t0

        from .metrics import compute_metrics
        from .config import index_to_name

        # class count comes from the model, never guessed from the labels
        n_cls = int(getattr(model, "num_classes", 0) or 0)
        if n_cls <= 0 and not va["empty"]:
            n_cls = int(max(va["y_pred"].max(), va["y_true"].max())) + 1
        n_cls = n_cls or 4
        names = list(index_to_name(include_background=(n_cls == 5)).values())

        val_metrics = compute_metrics(va["y_true"], va["y_pred"], names,
                                      include_background=(n_cls == 5)) if not va["empty"] else {}
        score = float(val_metrics.get(monitor, float("nan"))) if val_metrics else float("nan")

        peak_gb = (torch.cuda.max_memory_allocated(device) / 1024 ** 3
                   if device.type == "cuda" else None)
        row = {
            "epoch": epoch,
            "train_loss": tr["loss"],
            "train_acc": tr["accuracy"],
            "train_n": tr["n_samples"],
            "val_loss": va["loss"],
            "val_acc": va["accuracy"],
            "val_n": va["n_samples"],
            "val_macro_f1": val_metrics.get("macro_f1") if val_metrics else None,
            "val_weighted_f1": val_metrics.get("weighted_f1") if val_metrics else None,
            "val_kappa": val_metrics.get("cohens_kappa") if val_metrics else None,
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_seconds": round(dt, 2),
            "peak_gpu_gb": round(peak_gb, 3) if peak_gb else None,
        }
        history.append(row)
        log_fn(
            f"epoch {epoch:3d}/{epochs} | train loss {tr['loss']:.4f} acc {tr['accuracy']:.4f}"
            f" | val loss {va['loss']:.4f} acc {va['accuracy']:.4f}"
            f" F1 {row['val_macro_f1'] if row['val_macro_f1'] is not None else float('nan'):.4f}"
            f" | {dt:.1f}s"
        )

        improved = stopper.step(score)
        if improved:
            best_score = score
            torch.save({
                "model_state": model.state_dict(),
                "epoch": epoch,
                "score": score,
                "monitor": monitor,
                "num_classes": n_cls,
                "input_spec": getattr(model, "input_spec", {}),
            }, best_path)
            log_fn(f"  -> new best {monitor}={score:.4f}, saved {best_path.name}")
        if stopper.triggered:
            log_fn(f"  early stopping after {stopper.bad_epochs} epochs without improvement")
            break

    torch.save({
        "model_state": model.state_dict(),
        "epoch": history[-1]["epoch"] if history else 0,
        "num_classes": int(getattr(model, "num_classes", 0)),
        "input_spec": getattr(model, "input_spec", {}),
    }, out_dir / "checkpoints" / "last.pt")

    with open(out_dir / "training_history.json", "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2)
    try:
        import pandas as pd
        pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)
    except Exception:
        pass

    return {
        "history": history,
        "best_score": best_score,
        "best_checkpoint": str(best_path),
        "peak_gpu_gb": (torch.cuda.max_memory_allocated(device) / 1024 ** 3
                        if device.type == "cuda" else None),
    }


# ---------------------------------------------------------------------------
# Inference cost measurement
# ---------------------------------------------------------------------------
@torch.no_grad()
def measure_inference(
    model: nn.Module,
    device: torch.device,
    image_shape=(1, 3, 10, 224, 224),
    warmup: int = 3,
    runs: int = 20,
) -> Dict[str, float]:
    """Latency + throughput for a single patch (includes device sync)."""
    model.eval()
    x = torch.randn(*image_shape, device=device)
    # (B, T): every model accepts a per-sample temporal availability mask
    m = torch.ones(image_shape[0], image_shape[1], device=device)
    yf = torch.zeros(image_shape[0], image_shape[1], device=device)
    use_yf = accepts_kwarg(model, "year_frac")

    def _call():
        if use_yf:
            return model(x, m, year_frac=yf)
        return model(x, m)

    for _ in range(warmup):
        _call()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        _call()
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / runs
    return {
        "batch_size": int(image_shape[0]),
        "latency_ms_per_batch": dt * 1000.0,
        "latency_ms_per_patch": dt * 1000.0 / image_shape[0],
        "throughput_patches_per_s": image_shape[0] / dt,
        "peak_gpu_gb": (torch.cuda.max_memory_allocated(device) / 1024 ** 3
                        if device.type == "cuda" else 0.0),
    }
