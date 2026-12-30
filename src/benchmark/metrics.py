"""Locked evaluation metrics and numerical safety checks."""

from typing import Dict, Optional
import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def check_finite_tensor(t: torch.Tensor, name: str = "tensor") -> bool:
    """Return True if tensor contains only finite values (no NaN or Inf)."""
    return bool(torch.isfinite(t).all().item())


def compute_classification_metrics(
    logits: np.ndarray, targets: np.ndarray
) -> Dict[str, float]:
    """Compute binary classification accuracy and ROC-AUC from 2-class logits."""
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64).reshape(-1)
    if not np.isfinite(logits).all():
        return {"accuracy": float("nan"), "roc_auc": float("nan")}
    # Numerically stable softmax for positive class probability
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_s = np.exp(shifted)
    probs = exp_s[:, 1] / np.sum(exp_s, axis=-1)
    preds = np.argmax(logits, axis=-1)
    acc = float(np.mean(preds == targets))
    if len(np.unique(targets)) < 2:
        auc = float("nan")
    else:
        auc = float(roc_auc_score(targets, probs))
    return {"accuracy": acc, "roc_auc": auc}


def compute_regression_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute MSE, RMSE, and NRMSE (RMSE / target std) for sequence regression."""
    preds = np.asarray(preds, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if not np.isfinite(preds).all():
        return {"mse": float("nan"), "rmse": float("nan"), "nrmse": float("nan")}
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.ndim == preds.ndim - 1:
            m = np.broadcast_to(m[..., None], preds.shape)
        diff = preds[m] - targets[m]
        tgt_vals = targets[m]
    else:
        diff = (preds - targets).reshape(-1)
        tgt_vals = targets.reshape(-1)
    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    tgt_std = float(np.std(tgt_vals))
    nrmse = float(rmse / max(tgt_std, 1e-12))
    return {"mse": mse, "rmse": rmse, "nrmse": nrmse}


def compute_regression_by_decade(
    preds: np.ndarray,
    targets: np.ndarray,
    dts: np.ndarray,
    decade_edges,
) -> Dict[str, Dict[str, float]]:
    """Compute per-dt-decade MSE and NRMSE for sequence regression tasks."""
    preds = np.asarray(preds, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    dts_flat = np.asarray(dts, dtype=np.float64).reshape(preds.shape[0], preds.shape[1])
    out: Dict[str, Dict[str, float]] = {}
    tgt_global_std = max(float(np.std(targets)), 1e-12)
    for label, lo, hi in decade_edges:
        sel = (dts_flat >= lo) & (dts_flat < hi)
        count = int(np.sum(sel))
        if count == 0:
            out[label] = {"count": 0, "mse": None, "nrmse": None}
            continue
        p_sel = preds[sel]
        t_sel = targets[sel]
        mse = float(np.mean((p_sel - t_sel) ** 2))
        nrmse = float(np.sqrt(mse) / tgt_global_std)
        out[label] = {"count": count, "mse": mse, "nrmse": nrmse}
    return out
