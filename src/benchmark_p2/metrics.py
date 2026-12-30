"""Locked Phase 2 evaluation metrics for stiff dynamical systems rollouts.

All physical-unit metrics are evaluated strictly on open-loop rollout steps
k >= 1 (excluding the observed initial condition at k = 0).
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import torch


def check_finite_tensor(t: torch.Tensor) -> bool:
    return bool(torch.isfinite(t).all().item())


def compute_per_species_nrmse(
    preds_phys: np.ndarray,
    targets_phys: np.ndarray,
    rollout_start: int = 1,
) -> Dict[str, object]:
    """Compute physical-scale per-species NRMSE (RMSE_d / std(y_true_d)) on steps >= rollout_start.

    Args:
        preds_phys: (N, T, D) predicted physical states
        targets_phys: (N, T, D) ground-truth physical states
        rollout_start: first step index included in open-loop rollout evaluation (default 1)
    """
    p = np.asarray(preds_phys[:, rollout_start:, :], dtype=np.float64)
    y = np.asarray(targets_phys[:, rollout_start:, :], dtype=np.float64)
    D = y.shape[-1]

    if not np.isfinite(p).all():
        return {
            "nrmse": float("nan"),
            "worst_species_nrmse": float("nan"),
            "median_species_nrmse": float("nan"),
            "per_species_nrmse": [float("nan")] * D,
            "mse_norm": float("nan"),
        }

    per_species: List[float] = []
    norm_sq_errs: List[float] = []
    for d in range(D):
        pd = p[:, :, d]
        yd = y[:, :, d]
        std_d = float(np.std(yd))
        denom = max(std_d, 1e-30)
        rmse_d = float(np.sqrt(np.mean((pd - yd) ** 2)))
        nrmse_d = rmse_d / denom
        per_species.append(float(nrmse_d))
        norm_sq_errs.append(float(nrmse_d ** 2))

    return {
        "nrmse": float(np.mean(per_species)),
        "worst_species_nrmse": float(np.max(per_species)),
        "median_species_nrmse": float(np.median(per_species)),
        "per_species_nrmse": per_species,
        "mse_norm": float(np.mean(norm_sq_errs)),
    }


def _find_zero_crossings(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Linearly interpolate all zero crossings of 1D series x(t)."""
    crossings: List[float] = []
    for i in range(len(x) - 1):
        x0, x1 = float(x[i]), float(x[i + 1])
        if x0 == 0.0:
            crossings.append(float(t[i]))
        elif (x0 < 0.0 < x1) or (x0 > 0.0 > x1):
            frac = abs(x0) / max(abs(x0 - x1), 1e-12)
            crossings.append(float(t[i] + frac * (t[i + 1] - t[i])))
    return np.asarray(crossings, dtype=np.float64)


def compute_vdp_jump_metrics(
    preds_phys: np.ndarray,
    targets_phys: np.ndarray,
    times: np.ndarray,
    match_tol: float = 2.0,
) -> Dict[str, float]:
    """Compute Van der Pol relaxation-jump timing MAE and detection recall/F1."""
    if not np.isfinite(preds_phys).all():
        return {
            "jump_timing_mae": float("nan"),
            "jump_recall": float("nan"),
            "jump_f1": float("nan"),
        }
    timing_errs: List[float] = []
    tp = 0
    total_true = 0
    total_pred = 0
    N = preds_phys.shape[0]
    for i in range(N):
        t_i = np.asarray(times[i], dtype=np.float64)
        z_true = _find_zero_crossings(t_i, targets_phys[i, :, 0])
        z_pred = _find_zero_crossings(t_i, preds_phys[i, :, 0])
        total_true += len(z_true)
        total_pred += len(z_pred)
        used = set()
        for zt in z_true:
            if len(z_pred) == 0:
                continue
            dists = np.abs(z_pred - zt)
            best_idx = int(np.argmin(dists))
            if best_idx not in used and dists[best_idx] <= match_tol:
                used.add(best_idx)
                tp += 1
                timing_errs.append(float(dists[best_idx]))
            else:
                # Penalize missed jump by match_tol in timing error
                timing_errs.append(float(match_tol))
    prec = tp / max(total_pred, 1)
    rec = tp / max(total_true, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
    return {
        "jump_timing_mae": float(np.mean(timing_errs)) if timing_errs else float("nan"),
        "jump_recall": float(rec),
        "jump_f1": float(f1),
    }


def compute_rober_metrics(
    preds_phys: np.ndarray,
    targets_phys: np.ndarray,
    rollout_start: int = 1,
) -> Dict[str, object]:
    """Compute Robertson per-species NRMSE, explicit trace y2 NRMSE, and mass conservation."""
    base = compute_per_species_nrmse(preds_phys, targets_phys, rollout_start=rollout_start)
    if not np.isfinite(preds_phys).all():
        base.update(
            {
                "y1_nrmse": float("nan"),
                "y2_nrmse": float("nan"),
                "y3_nrmse": float("nan"),
                "mass_err_mean": float("nan"),
                "mass_err_max": float("nan"),
            }
        )
        return base
    per_sp = base["per_species_nrmse"]
    p = np.asarray(preds_phys[:, rollout_start:, :], dtype=np.float64)
    mass_err = np.abs(np.sum(p, axis=-1) - 1.0)
    base.update(
        {
            "y1_nrmse": float(per_sp[0]),
            "y2_nrmse": float(per_sp[1]),
            "y3_nrmse": float(per_sp[2]),
            "mass_err_mean": float(np.mean(mass_err)),
            "mass_err_max": float(np.max(mass_err)),
        }
    )
    return base


def _detect_spikes(
    t: np.ndarray, v: np.ndarray, threshold: float = 0.0, min_sep: float = 2.0
) -> List[Tuple[float, float]]:
    """Detect action-potential peaks (V > threshold) returning list of (t_peak, V_peak)."""
    peaks: List[Tuple[float, float]] = []
    n = len(v)
    in_spike = False
    seg_start = 0
    for i in range(n):
        if v[i] > threshold and not in_spike:
            in_spike = True
            seg_start = i
        elif (v[i] <= threshold or i == n - 1) and in_spike:
            seg_end = i if v[i] <= threshold else n
            seg_idx = seg_start + int(np.argmax(v[seg_start:seg_end]))
            t_pk = float(t[seg_idx])
            v_pk = float(v[seg_idx])
            if not peaks or (t_pk - peaks[-1][0]) >= min_sep:
                peaks.append((t_pk, v_pk))
            elif v_pk > peaks[-1][1]:
                peaks[-1] = (t_pk, v_pk)
            in_spike = False
    return peaks


def compute_hh_spike_metrics(
    preds_phys: np.ndarray,
    targets_phys: np.ndarray,
    times: np.ndarray,
    match_tol_ms: float = 1.5,
) -> Dict[str, float]:
    """Compute Hodgkin-Huxley spike detection F1, peak voltage MAE (mV), and timing MAE (ms)."""
    if not np.isfinite(preds_phys).all():
        return {
            "voltage_nrmse": float("nan"),
            "spike_f1": float("nan"),
            "spike_precision": float("nan"),
            "spike_recall": float("nan"),
            "spike_timing_mae_ms": float("nan"),
            "spike_peak_mae_mv": float("nan"),
        }
    v_pred = np.asarray(preds_phys[:, 1:, 0], dtype=np.float64)
    v_true = np.asarray(targets_phys[:, 1:, 0], dtype=np.float64)
    voltage_nrmse = float(np.sqrt(np.mean((v_pred - v_true) ** 2)) / max(float(np.std(v_true)), 1e-12))

    tp = 0
    total_true = 0
    total_pred = 0
    t_errs: List[float] = []
    v_errs: List[float] = []

    for i in range(preds_phys.shape[0]):
        t_i = np.asarray(times[i, 1:], dtype=np.float64)
        p_true = _detect_spikes(t_i, v_true[i])
        p_pred = _detect_spikes(t_i, v_pred[i])
        total_true += len(p_true)
        total_pred += len(p_pred)
        used = set()
        for tt, vt in p_true:
            if not p_pred:
                continue
            dists = [abs(tp_ - tt) for tp_, _ in p_pred]
            best_j = int(np.argmin(dists))
            if best_j not in used and dists[best_j] <= match_tol_ms:
                used.add(best_j)
                tp += 1
                t_errs.append(float(dists[best_j]))
                v_errs.append(float(abs(p_pred[best_j][1] - vt)))

    prec = tp / max(total_pred, 1)
    rec = tp / max(total_true, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
    return {
        "voltage_nrmse": voltage_nrmse,
        "spike_f1": float(f1),
        "spike_precision": float(prec),
        "spike_recall": float(rec),
        "spike_timing_mae_ms": float(np.mean(t_errs)) if t_errs else float(match_tol_ms),
        "spike_peak_mae_mv": float(np.mean(v_errs)) if v_errs else float("nan"),
    }


def compute_nrmse_by_decade(
    preds_phys: np.ndarray,
    targets_phys: np.ndarray,
    dts: np.ndarray,
    decade_edges,
    rollout_start: int = 1,
) -> Dict[str, Dict[str, Optional[float]]]:
    """Compute per-dt-decade mean per-species NRMSE on open-loop rollout steps."""
    p = np.asarray(preds_phys[:, rollout_start:, :], dtype=np.float64)
    y = np.asarray(targets_phys[:, rollout_start:, :], dtype=np.float64)
    dt_r = np.asarray(dts[:, rollout_start:], dtype=np.float64)
    D = y.shape[-1]
    global_stds = np.maximum(np.std(y.reshape(-1, D), axis=0), 1e-30)

    out: Dict[str, Dict[str, Optional[float]]] = {}
    for label, lo, hi in decade_edges:
        sel = (dt_r >= lo) & (dt_r < hi)
        cnt = int(np.sum(sel))
        if cnt == 0:
            out[label] = {"count": 0, "nrmse": None}
            continue
        diff = p[sel] - y[sel]  # (cnt, D)
        per_sp = np.sqrt(np.mean(diff ** 2, axis=0)) / global_stds
        out[label] = {"count": cnt, "nrmse": float(np.mean(per_sp))}
    return out
