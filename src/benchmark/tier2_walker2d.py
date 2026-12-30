"""Locked Tier 2 Benchmark 3: Irregular Walker2d Kinematic Modeling.

Uses the canonical rollout file split and preprocessing from
https://github.com/raminmh/CfC (irregular_sampled_datasets.py):
- `walker2d_standard`: Exact canonical Walker2dImitationData(seq_len=64) split
  (shuffle seed 125487, keep-prob 0.9 with seed 891374, stride 16).
- `walker2d_bursty`: Bursty-dropout stress split on the EXACT same canonical
  train/valid/test rollout files, alternating dense bursts (dt=1) with
  amplified multi-scale blackout gaps (dt up to 120 frames).

This file is part of the locked referee harness.
"""

import os
from typing import Dict, List, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset

WALKER_DIR = "data/walker"
SEQ_LEN = 64


def _get_canonical_walker_files(
    data_dir: str = WALKER_DIR,
) -> Tuple[List[str], List[str], List[str]]:
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"Walker2d data directory not found at '{data_dir}'. "
            "Download walker.zip from https://people.csail.mit.edu/mlechner/datasets/walker.zip."
        )
    all_files = sorted(
        [os.path.join(data_dir, d) for d in os.listdir(data_dir) if d.endswith(".npy")]
    )
    if len(all_files) == 0:
        raise FileNotFoundError(f"No .npy rollout files found in '{data_dir}'.")

    # Exact canonical split from raminmh/CfC irregular_sampled_datasets.py
    np.random.RandomState(125487).shuffle(all_files)
    test_n = int(0.15 * len(all_files))
    valid_n = int((0.15 + 0.1) * len(all_files))
    test_files = all_files[:test_n]
    valid_files = all_files[test_n:valid_n]
    train_files = all_files[valid_n:]
    return train_files, valid_files, test_files


def _load_rollouts(files: List[str]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    all_x, all_y = [], []
    for f in files:
        arr = np.load(f)
        all_x.append(arr[:-1, :].astype(np.float32))
        all_y.append(arr[1:, :].astype(np.float32))
    return all_x, all_y


def _perturb_standard(
    set_x: List[np.ndarray],
    set_y: List[np.ndarray],
    rng: np.random.RandomState,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Exact perturbation logic from raminmh/CfC Walker2dImitationData."""
    out_x, out_t, out_y = [], [], []
    for seq_x, seq_y in zip(set_x, set_y):
        new_x, new_times, new_y = [], [], []
        skip = 0
        for t in range(seq_y.shape[0]):
            skip += 1
            if rng.rand() < 0.9:
                new_x.append(seq_x[t])
                new_times.append(float(skip))
                new_y.append(seq_y[t])
                skip = 0
        out_x.append(np.stack(new_x, axis=0))
        out_t.append(np.array(new_times, dtype=np.float32))
        out_y.append(np.stack(new_y, axis=0))
    return out_x, out_t, out_y


def _perturb_bursty(
    set_x: List[np.ndarray],
    set_y: List[np.ndarray],
    seed: int,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Bursty-dropout stress schedule: dense bursts (dt=1) + multi-scale gaps up to 120."""
    rng = np.random.RandomState(seed)
    out_x, out_t, out_y = [], [], []
    for seq_x, seq_y in zip(set_x, set_y):
        T = seq_y.shape[0]
        new_x, new_times, new_y = [], [], []
        t = 0
        prev_t = -1
        while t < T:
            burst_len = int(rng.randint(4, 11))
            for _ in range(burst_len):
                if t >= T:
                    break
                dt = 1.0 if prev_t < 0 else float(t - prev_t)
                new_x.append(seq_x[t])
                new_times.append(dt)
                new_y.append(seq_y[t])
                prev_t = t
                t += 1
            if t >= T:
                break
            u = rng.rand()
            if u < 0.35:
                gap = int(rng.randint(2, 8))
            elif u < 0.70:
                gap = int(rng.randint(8, 30))
            else:
                gap = int(rng.randint(30, 120))
            t += gap
        if len(new_x) > 0:
            out_x.append(np.stack(new_x, axis=0))
            out_t.append(np.array(new_times, dtype=np.float32))
            out_y.append(np.stack(new_y, axis=0))
    return out_x, out_t, out_y


def _align_windows(
    set_x: List[np.ndarray],
    set_t: List[np.ndarray],
    set_y: List[np.ndarray],
    seq_len: int = SEQ_LEN,
    stride: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ts, ys = [], [], []
    for seq_x, seq_t, seq_y in zip(set_x, set_t, set_y):
        n = seq_y.shape[0]
        for start in range(0, n - seq_len, stride):
            xs.append(seq_x[start : start + seq_len])
            ts.append(seq_t[start : start + seq_len])
            ys.append(seq_y[start : start + seq_len])
    return (
        np.stack(xs, axis=0).astype(np.float32),
        np.stack(ts, axis=0).astype(np.float32),
        np.stack(ys, axis=0).astype(np.float32),
    )


class Walker2dDataset(Dataset):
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


def load_walker2d_benchmark(
    regime: str, data_dir: str = WALKER_DIR
) -> Dict[str, Walker2dDataset]:
    """Load canonical standard or bursty-dropout Walker2d splits + 5x dt-shift eval."""
    train_files, valid_files, test_files = _get_canonical_walker_files(data_dir)
    tr_rx, tr_ry = _load_rollouts(train_files)
    va_rx, va_ry = _load_rollouts(valid_files)
    te_rx, te_ry = _load_rollouts(test_files)

    if regime == "walker2d_standard":
        rng = np.random.RandomState(891374)
        tr_px, tr_pt, tr_py = _perturb_standard(tr_rx, tr_ry, rng)
        va_px, va_pt, va_py = _perturb_standard(va_rx, va_ry, rng)
        te_px, te_pt, te_py = _perturb_standard(te_rx, te_ry, rng)
        stride = SEQ_LEN // 4  # 16 (canonical)
    elif regime == "walker2d_bursty":
        tr_px, tr_pt, tr_py = _perturb_bursty(tr_rx, tr_ry, seed=991374)
        va_px, va_pt, va_py = _perturb_bursty(va_rx, va_ry, seed=991375)
        te_px, te_pt, te_py = _perturb_bursty(te_rx, te_ry, seed=991376)
        stride = 6
    else:
        raise ValueError(f"Unknown Walker2d regime: {regime}")

    tr_x, tr_t, tr_y = _align_windows(tr_px, tr_pt, tr_py, SEQ_LEN, stride)
    va_x, va_t, va_y = _align_windows(va_px, va_pt, va_py, SEQ_LEN, stride)
    te_x, te_t, te_y = _align_windows(te_px, te_pt, te_py, SEQ_LEN, stride)

    return {
        "train": Walker2dDataset(tr_x, tr_t, tr_y),
        "val": Walker2dDataset(va_x, va_t, va_y),
        "test": Walker2dDataset(te_x, te_t, te_y),
        "test_5x_finer": Walker2dDataset(te_x, te_t * 0.2, te_y),
        "test_5x_coarser": Walker2dDataset(te_x, te_t * 5.0, te_y),
    }
