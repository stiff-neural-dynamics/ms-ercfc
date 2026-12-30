"""Locked Tier 1 Benchmark 2: Multi-Scale Irregular Continuous-Signal Tracking.

Clean, smooth, strictly NON-STIFF 3-mode coupled damped harmonic oscillator with
exact analytic continuous-time solution z(t) = expm(A * t) z(0), sampled on
irregular burst/gap schedules where dt spans [1e-3, 1e2] within EVERY sequence.

- Partial observation: model receives only the 3 positions q(t_k) and step gap
  dt_k = t_{k+1} - t_k, and predicts q(t_{k+1}) (3 unobserved velocities must be
  tracked continuously in the hidden state).
- Zero-shot 5x finer and 5x coarser shift sets evaluate the EXACT analytic ODE
  at 0.2x and 5.0x scaled dt schedules without retraining.

This file is part of the locked referee harness.
"""

from typing import Dict, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset

SEQ_LEN = 64


def _build_oscillator_matrix() -> np.ndarray:
    """Construct a smooth, non-stiff 3-mass coupled damped oscillator matrix A (6x6).

    State z = [q1, q2, q3, v1, v2, v3].
    Eigenfrequencies span ~[0.055, 0.115] rad/s (ratio ~2.1, strictly non-stiff)
    and light damping ratios (~0.015) keep trajectories lively over t in [0, 450].
    """
    k1, k2, k3 = 0.0024, 0.0052, 0.0095
    k12, k23 = 0.0014, 0.0019
    c1, c2, c3 = 0.0014, 0.0018, 0.0022

    K = np.array(
        [
            [k1 + k12, -k12, 0.0],
            [-k12, k2 + k12 + k23, -k23],
            [0.0, -k23, k3 + k23],
        ],
        dtype=np.float64,
    )
    C = np.diag([c1, c2, c3]).astype(np.float64)

    A = np.zeros((6, 6), dtype=np.float64)
    A[:3, 3:] = np.eye(3, dtype=np.float64)
    A[3:, :3] = -K
    A[3:, 3:] = -C
    return A


def _sample_multiscale_schedule(
    rng: np.random.RandomState, seq_len: int = SEQ_LEN
) -> np.ndarray:
    """Sample a 64-step burst/gap dt schedule spanning [1e-3, 1e2] with all 6 decades populated."""
    burst_1 = 10.0 ** rng.uniform(-3.0, -2.0, size=14)
    fast_1 = 10.0 ** rng.uniform(-2.0, -1.0, size=12)
    med_1 = 10.0 ** rng.uniform(-1.0, 0.0, size=14)
    slow_1 = 10.0 ** rng.uniform(0.0, 1.0, size=16)
    gaps_1 = 10.0 ** rng.uniform(1.0, 2.0, size=8)

    b_clusters = np.array_split(burst_1, 3)
    f_clusters = np.array_split(fast_1, 3)
    tokens = (
        [c for c in b_clusters]
        + [c for c in f_clusters]
        + [np.array([v]) for v in med_1]
        + [np.array([v]) for v in slow_1]
        + [np.array([v]) for v in gaps_1]
    )
    order = rng.permutation(len(tokens))
    dts = np.concatenate([tokens[i] for i in order])[:seq_len]
    return dts.astype(np.float64)


def _generate_oscillator_split(
    n_samples: int,
    seed: int,
    dt_scale: float = 1.0,
    seq_len: int = SEQ_LEN,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate exact analytic trajectories using eigendecomposition of A."""
    A = _build_oscillator_matrix()
    eigvals, eigvecs = np.linalg.eig(A)
    eigvecs_inv = np.linalg.inv(eigvecs)

    # Characteristic frequency for balanced initial position/velocity energy
    omega_bar = 0.080
    rng = np.random.RandomState(seed)

    x_all = np.zeros((n_samples, seq_len, 3), dtype=np.float32)
    dt_all = np.zeros((n_samples, seq_len), dtype=np.float32)
    y_all = np.zeros((n_samples, seq_len, 3), dtype=np.float32)

    for i in range(n_samples):
        q0 = rng.normal(0.0, 1.0, size=3)
        v0 = rng.normal(0.0, omega_bar, size=3)
        z0 = np.concatenate([q0, v0]).astype(np.complex128)
        coeffs = eigvecs_inv @ z0

        dts = _sample_multiscale_schedule(rng, seq_len) * dt_scale
        ts = np.zeros(seq_len + 1, dtype=np.float64)
        ts[1:] = np.cumsum(dts)

        # Analytic evaluation z(t_k) = V diag(exp(lambda * t_k)) V^{-1} z0
        exp_lt = np.exp(np.outer(ts, eigvals))  # (T+1, 6)
        traj = np.real((exp_lt * coeffs[None, :]) @ eigvecs.T)  # (T+1, 6)
        pos = traj[:, :3]

        x_all[i] = pos[:-1].astype(np.float32)
        dt_all[i] = dts.astype(np.float32)
        y_all[i] = pos[1:].astype(np.float32)

    return x_all, dt_all, y_all


class OscillatorDataset(Dataset):
    def __init__(self, x: np.ndarray, dt: np.ndarray, y: np.ndarray):
        self.x = torch.from_numpy(x)
        self.dt = torch.from_numpy(dt)
        self.y = torch.from_numpy(y)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int):
        return {
            "x": self.x[idx],
            "dt": self.dt[idx],
            "y": self.y[idx],
        }


def load_oscillator_benchmark() -> Dict[str, OscillatorDataset]:
    """Load locked train/val/test and exact analytic 5x finer/coarser test splits."""
    tr_x, tr_dt, tr_y = _generate_oscillator_split(6400, seed=314159, dt_scale=1.0)
    va_x, va_dt, va_y = _generate_oscillator_split(800, seed=271828, dt_scale=1.0)
    te_x, te_dt, te_y = _generate_oscillator_split(1600, seed=161803, dt_scale=1.0)
    te_fx, te_fdt, te_fy = _generate_oscillator_split(1600, seed=161803, dt_scale=0.2)
    te_cx, te_cdt, te_cy = _generate_oscillator_split(1600, seed=161803, dt_scale=5.0)

    return {
        "train": OscillatorDataset(tr_x, tr_dt, tr_y),
        "val": OscillatorDataset(va_x, va_dt, va_y),
        "test": OscillatorDataset(te_x, te_dt, te_y),
        "test_5x_finer": OscillatorDataset(te_fx, te_fdt, te_fy),
        "test_5x_coarser": OscillatorDataset(te_cx, te_cdt, te_cy),
    }
