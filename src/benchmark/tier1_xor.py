"""Locked Tier 1 Benchmark 1: Event-Based Irregular Bit-Stream XOR.

Two regimes:
1. `xor_standard`: Canonical event-based run-length encoded bit-stream XOR from
   Hasani et al. (Nature Machine Intelligence 2022) / raminmh/CfC.
2. `xor_multiscale`: Multi-scale burst/gap event-based refractory XOR where
   inter-event time gaps dt span [1e-3, 1e2] within EVERY sequence and dt is
   strictly causal for the parity label (refractory threshold tau_ref = 0.03).

This file is part of the locked referee harness.
"""

from typing import Dict, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset

PAD_SIZE = 16
REFRACTORY_TAU = 0.03
REFRACTORY_LOW = 0.02
REFRACTORY_HIGH = 0.05


def _generate_standard_xor_split(
    size: int, seed: int, pad_size: int = PAD_SIZE
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate canonical event-based XOR matching raminmh/CfC XORData (low=2)."""
    rng = np.random.RandomState(seed)
    events_all = np.zeros((size, pad_size, 1), dtype=np.float32)
    dt_all = np.ones((size, pad_size), dtype=np.float32)  # safe dummy on pad
    mask_all = np.zeros((size, pad_size), dtype=np.float32)
    labels_all = np.zeros((size,), dtype=np.int64)

    for idx in range(size):
        label = 0
        last_char = -1
        write_idx = 0
        elapsed_counter = 0
        length = int(rng.randint(low=2, high=pad_size))
        char = 0
        for _ in range(length):
            elapsed_counter += 1
            char = int(rng.randint(low=0, high=2))
            label += char
            if last_char != char:
                events_all[idx, write_idx, 0] = float(char)
                dt_all[idx, write_idx] = float(elapsed_counter) / float(pad_size)
                mask_all[idx, write_idx] = 1.0
                write_idx += 1
                elapsed_counter = 0
                if write_idx >= pad_size - 1:
                    break
            last_char = char
        if elapsed_counter > 0 and write_idx < pad_size:
            events_all[idx, write_idx, 0] = float(char)
            dt_all[idx, write_idx] = float(elapsed_counter) / float(pad_size)
            mask_all[idx, write_idx] = 1.0
        labels_all[idx] = label % 2

    return events_all, dt_all, mask_all, labels_all


def _sample_multiscale_dts(rng: np.random.RandomState, length: int) -> np.ndarray:
    """Sample a multi-scale burst/gap dt vector spanning [1e-3, 1e2] in every sequence.

    Excludes the narrow ambiguity band (0.02, 0.05) around tau_ref = 0.03 so
    the Bayes-optimal classification accuracy is strictly 100%.
    """
    # Guaranteed coverage across all 5 log-decades within every sequence (length >= 6)
    decades = [
        (1e-3, 1e-2, 1),             # micro-burst (< tau_ref)
        (1e-2, REFRACTORY_LOW, 1),   # fast sub-refractory (< tau_ref)
        (REFRACTORY_HIGH, 1e-1, 1),  # fast post-refractory (>= tau_ref)
        (1e-1, 1e0, 1),              # medium (>= tau_ref)
        (1e0, 1e1, 1),               # slow (>= tau_ref)
        (1e1, 1e2, 1),               # long silent gap (>= tau_ref)
    ]
    vals = []
    for lo, hi, cnt in decades:
        log_u = rng.uniform(np.log10(lo), np.log10(hi), size=cnt)
        vals.append(10.0 ** log_u)
    base = np.concatenate(vals)
    rem = length - len(base)
    if rem > 0:
        # Sample remaining steps from micro-burst band (40%) or post-refractory decades (60%)
        extra = np.empty(rem, dtype=np.float64)
        is_burst = rng.rand(rem) < 0.40
        n_b = int(np.sum(is_burst))
        if n_b > 0:
            extra[is_burst] = 10.0 ** rng.uniform(
                np.log10(1e-3), np.log10(REFRACTORY_LOW), size=n_b
            )
        if rem - n_b > 0:
            extra[~is_burst] = 10.0 ** rng.uniform(
                np.log10(REFRACTORY_HIGH), np.log10(1e2), size=rem - n_b
            )
        all_dts = np.concatenate([base, extra])
    else:
        all_dts = base[:length]

    # Interleave micro-burst clusters with non-bursts and silent gaps
    bursts = all_dts[all_dts < REFRACTORY_TAU]
    non_bursts = all_dts[all_dts >= REFRACTORY_TAU]
    rng.shuffle(bursts)
    rng.shuffle(non_bursts)

    if len(bursts) >= 2:
        n_clusters = min(len(bursts), int(rng.randint(1, min(4, len(bursts)) + 1)))
        split_pts = sorted(
            rng.choice(range(1, len(bursts)), size=max(0, n_clusters - 1), replace=False)
        )
        clusters = np.split(bursts, split_pts)
    else:
        clusters = [bursts] if len(bursts) > 0 else []

    tokens = [c for c in clusters if len(c) > 0] + [np.array([v]) for v in non_bursts]
    order = rng.permutation(len(tokens))
    seq_dts = np.concatenate([tokens[i] for i in order]).astype(np.float32)
    return seq_dts[:length]


def _generate_multiscale_xor_split(
    size: int, seed: int, pad_size: int = PAD_SIZE
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate multi-scale burst/gap refractory event-based XOR."""
    rng = np.random.RandomState(seed)
    events_all = np.zeros((size, pad_size, 1), dtype=np.float32)
    dt_all = np.ones((size, pad_size), dtype=np.float32)
    mask_all = np.zeros((size, pad_size), dtype=np.float32)
    labels_all = np.zeros((size,), dtype=np.int64)

    for idx in range(size):
        length = int(rng.randint(low=6, high=pad_size + 1))
        bits = rng.randint(low=0, high=2, size=length).astype(np.float32)
        dts = _sample_multiscale_dts(rng, length)

        events_all[idx, :length, 0] = bits
        dt_all[idx, :length] = dts
        mask_all[idx, :length] = 1.0

        valid_ones = np.sum((bits > 0.5) & (dts >= REFRACTORY_TAU))
        labels_all[idx] = int(valid_ones % 2)

    return events_all, dt_all, mask_all, labels_all


class XORDataset(Dataset):
    def __init__(
        self,
        events: np.ndarray,
        dts: np.ndarray,
        mask: np.ndarray,
        labels: np.ndarray,
    ):
        self.events = torch.from_numpy(events)
        self.dts = torch.from_numpy(dts)
        self.mask = torch.from_numpy(mask)
        self.labels = torch.from_numpy(labels)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int):
        return {
            "x": self.events[idx],
            "dt": self.dts[idx],
            "step_mask": self.mask[idx],
            "y": self.labels[idx],
        }


def load_xor_benchmark(regime: str) -> Dict[str, XORDataset]:
    """Load locked train/val/test splits and zero-shot dt-shift test splits."""
    if regime == "xor_standard":
        gen = _generate_standard_xor_split
        seeds = (1234984, 987654, 48736)
    elif regime == "xor_multiscale":
        gen = _generate_multiscale_xor_split
        seeds = (2234984, 2987654, 248736)
    else:
        raise ValueError(f"Unknown XOR regime: {regime}")

    tr_e, tr_dt, tr_m, tr_y = gen(16000, seeds[0])
    va_e, va_dt, va_m, va_y = gen(2000, seeds[1])
    te_e, te_dt, te_m, te_y = gen(4000, seeds[2])

    # Zero-shot 5x finer and 5x coarser dt-scale shifts (without retraining)
    te_dt_finer = te_dt.copy()
    te_dt_coarser = te_dt.copy()
    valid_bool = te_m > 0.5
    te_dt_finer[valid_bool] = te_dt[valid_bool] * 0.2
    te_dt_coarser[valid_bool] = te_dt[valid_bool] * 5.0

    if regime == "xor_multiscale":
        # Ground-truth physical refractory rule evaluated under shifted dt
        te_y_finer = (
            np.sum((te_e[:, :, 0] > 0.5) & valid_bool & (te_dt_finer >= REFRACTORY_TAU), axis=1) % 2
        ).astype(np.int64)
        te_y_coarser = (
            np.sum((te_e[:, :, 0] > 0.5) & valid_bool & (te_dt_coarser >= REFRACTORY_TAU), axis=1) % 2
        ).astype(np.int64)
    else:
        # Standard XOR: clock-unit scaling stability against true bit-stream parity
        te_y_finer = te_y.copy()
        te_y_coarser = te_y.copy()

    return {
        "train": XORDataset(tr_e, tr_dt, tr_m, tr_y),
        "val": XORDataset(va_e, va_dt, va_m, va_y),
        "test": XORDataset(te_e, te_dt, te_m, te_y),
        "test_5x_finer": XORDataset(te_e, te_dt_finer, te_m, te_y_finer),
        "test_5x_coarser": XORDataset(te_e, te_dt_coarser, te_m, te_y_coarser),
    }
