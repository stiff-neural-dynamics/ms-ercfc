"""Shared dataset wrapper, multi-scale time-grid generators, and NPZ caching for Tier 3."""

import os
from typing import Dict, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset

P2_DATA_DIR = "data/p2_datasets"


def sample_multiscale_grid(
    rng: np.random.Generator,
    n_steps: int,
    t_end: float,
    log_dt_min: float = -3.0,
    log_dt_max: float = 0.5,
    burst_prob: float = 0.45,
) -> np.ndarray:
    """Sample a state-independent multi-scale burst/gap time grid t_0=0 < t_1 < ... < t_n = t_end.

    Combines log-uniform micro-bursts and wide slow-glide gaps independently of the
    dynamical state so sampling density never leaks jump or transition locations.
    """
    n_intervals = n_steps - 1
    raw_dts = np.empty(n_intervals, dtype=np.float64)
    i = 0
    while i < n_intervals:
        if rng.random() < burst_prob:
            # Micro-burst of 2-5 tightly spaced steps
            burst_len = int(min(rng.integers(2, 6), n_intervals - i))
            lo = log_dt_min
            hi = log_dt_min + 0.35 * (log_dt_max - log_dt_min)
            raw_dts[i : i + burst_len] = 10.0 ** rng.uniform(lo, hi, size=burst_len)
            i += burst_len
        else:
            # Wide gap or medium step
            lo = log_dt_min + 0.50 * (log_dt_max - log_dt_min)
            hi = log_dt_max
            raw_dts[i] = 10.0 ** rng.uniform(lo, hi)
            i += 1
    # Rescale exactly to [0, t_end]
    dts = raw_dts * (t_end / np.sum(raw_dts))
    t = np.concatenate(([0.0], np.cumsum(dts)))
    t[-1] = t_end
    return t


def sample_log_irregular_grid(
    rng: np.random.Generator,
    n_steps: int,
    t_min: float,
    t_max: float,
    min_log_gap: float = 0.015,
) -> np.ndarray:
    """Sample t_0 = 0 followed by n_steps - 1 sorted log-irregular timestamps in [t_min, t_max].

    Mixes stratified log-decade anchors with random log-bursts so dt spans many orders
    of magnitude cleanly from t_min to t_max while avoiding duplicate timestamps.
    """
    m = n_steps - 1
    log_lo = np.log10(t_min)
    log_hi = np.log10(t_max)
    # Stratified log-grid with strong irregular jitter + burst perturbations
    base = np.linspace(log_lo, log_hi, m)
    span = (log_hi - log_lo) / max(m - 1, 1)
    jitter = rng.uniform(-0.42 * span, 0.42 * span, size=m)
    # Keep endpoints anchored near t_min and exactly at t_max
    log_t = np.clip(base + jitter, log_lo, log_hi)
    log_t[0] = log_lo + rng.uniform(0.0, 0.25 * span)
    log_t[-1] = log_hi
    log_t = np.sort(log_t)
    # Enforce strict monotonicity with minimum log separation
    for k in range(1, m):
        if log_t[k] - log_t[k - 1] < min_log_gap:
            log_t[k] = min(log_hi, log_t[k - 1] + min_log_gap)
    # Re-sort and ensure final point is exact t_max
    log_t[-1] = log_hi
    for k in range(m - 2, -1, -1):
        if log_t[k + 1] - log_t[k] < min_log_gap * 0.5:
            log_t[k] = log_t[k + 1] - min_log_gap * 0.5
    t_pos = 10.0 ** log_t
    t_pos[-1] = t_max
    return np.concatenate(([0.0], t_pos))


class StiffRolloutDataset(Dataset):
    """Open-loop or causally forced stiff ODE trajectory dataset."""

    def __init__(
        self,
        x: np.ndarray,
        dt: np.ndarray,
        y: np.ndarray,
        y_raw: np.ndarray,
        t: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
    ):
        self.x = torch.from_numpy(np.asarray(x, dtype=np.float32))
        self.dt = torch.from_numpy(np.asarray(dt, dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(y, dtype=np.float32))
        self.y_raw = np.asarray(y_raw, dtype=np.float64)
        self.t = np.asarray(t, dtype=np.float64)
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "x": self.x[idx],
            "dt": self.dt[idx],
            "y": self.y[idx],
        }

    def denormalize(self, y_norm: np.ndarray) -> np.ndarray:
        """Map normalized model predictions back to physical units in float64."""
        return np.asarray(y_norm, dtype=np.float64) * self.std + self.mean


def build_autonomous_inputs(
    y_raw: np.ndarray,
    t: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct open-loop inputs (x, dt, y_norm) from physical trajectories (N, T, D)."""
    N, T, D = y_raw.shape
    y_norm = ((y_raw - mean[None, None, :]) / std[None, None, :]).astype(np.float32)
    x = np.zeros((N, T, D + 1), dtype=np.float32)
    x[:, 0, :D] = y_norm[:, 0, :]
    x[:, 0, D] = 1.0  # IC flag at k=0; strictly 0 for k >= 1 (true open-loop rollout)
    dt = np.zeros((N, T), dtype=np.float32)
    dt[:, 1:] = np.diff(t, axis=1).astype(np.float32)
    return x, dt, y_norm


def save_split_dict_npz(path: str, splits: Dict[str, StiffRolloutDataset]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arrays: Dict[str, np.ndarray] = {}
    split_names = sorted(splits.keys())
    arrays["__splits__"] = np.asarray(split_names)
    first = splits[split_names[0]]
    arrays["__mean__"] = first.mean
    arrays["__std__"] = first.std
    for name in split_names:
        ds = splits[name]
        arrays[f"{name}__x"] = ds.x.numpy()
        arrays[f"{name}__dt"] = ds.dt.numpy()
        arrays[f"{name}__y"] = ds.y.numpy()
        arrays[f"{name}__y_raw"] = ds.y_raw
        arrays[f"{name}__t"] = ds.t
    np.savez_compressed(path, **arrays)


def load_split_dict_npz(path: str) -> Dict[str, StiffRolloutDataset]:
    data = np.load(path, allow_pickle=False)
    split_names = [str(s) for s in data["__splits__"].tolist()]
    mean = data["__mean__"]
    std = data["__std__"]
    out: Dict[str, StiffRolloutDataset] = {}
    for name in split_names:
        out[name] = StiffRolloutDataset(
            x=data[f"{name}__x"],
            dt=data[f"{name}__dt"],
            y=data[f"{name}__y"],
            y_raw=data[f"{name}__y_raw"],
            t=data[f"{name}__t"],
            mean=mean,
            std=std,
        )
    return out
