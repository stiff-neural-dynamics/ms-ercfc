"""Locked Tier 2 Benchmark 4: PhysioNet Challenge 2012 ICU Mortality.

Uses canonical set-a (4,000 labeled ICU patients), exact 41 physiological
variables, 0.016-hour quantization, and canonical 80/20 train/test split
(random_state=42) from https://github.com/raminmh/CfC (duv_physionet.py).

Fixes two methodological defects in the legacy duv_physionet.py collate script:
1. Elapsed time dt is computed as true positive physical hours dt[k] = tt[k] - tt[k-1]
   (fixing the `tt[:1] - tt[:-1]` negative-dt typo in legacy duv_physionet.py).
2. Feature normalization min/max is computed strictly on the training split
   (preventing test-set leakage), with a stratified 85/15 train/val holdout carved
   from the 80% training partition so the 20% test set remains untouched.

This file is part of the locked referee harness.
"""

import os
from typing import Dict, List, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

PHYSIO_ROOT = "data/physionet"
QUANTIZATION = 0.016

PARAMS: List[str] = [
    "Age", "Gender", "Height", "ICUType", "Weight", "Albumin", "ALP", "ALT",
    "AST", "Bilirubin", "BUN", "Cholesterol", "Creatinine", "DiasABP", "FiO2",
    "GCS", "Glucose", "HCO3", "HCT", "HR", "K", "Lactate", "Mg", "MAP",
    "MechVent", "Na", "NIDiasABP", "NIMAP", "NISysABP", "PaCO2", "PaO2", "pH",
    "Platelets", "RespRate", "SaO2", "SysABP", "Temp", "TroponinI",
    "TroponinT", "Urine", "WBC",
]
PARAMS_DICT: Dict[str, int] = {k: i for i, k in enumerate(PARAMS)}


def _parse_and_cache_physionet(root: str = PHYSIO_ROOT) -> List[Tuple]:
    processed_dir = os.path.join(root, "processed")
    os.makedirs(processed_dir, exist_ok=True)
    cache_path = os.path.join(processed_dir, f"set_a_q{QUANTIZATION}_clean.pt")
    if os.path.isfile(cache_path):
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    raw_dir = os.path.join(root, "raw")
    outcomes_file = os.path.join(raw_dir, "Outcomes-a.txt")
    set_a_dir = os.path.join(raw_dir, "set-a")
    if not os.path.isfile(outcomes_file) or not os.path.isdir(set_a_dir):
        raise FileNotFoundError(
            f"PhysioNet Challenge 2012 raw files not found under '{raw_dir}'."
        )

    outcomes: Dict[str, int] = {}
    with open(outcomes_file, "r") as f:
        for line in f.readlines()[1:]:
            parts = line.rstrip().split(",")
            outcomes[parts[0]] = int(float(parts[5]))

    n_params = len(PARAMS)
    patients = []
    # Sort deterministically by filename for cross-platform reproducibility
    txt_files = sorted([f for f in os.listdir(set_a_dir) if f.endswith(".txt")])
    for txtfile in txt_files:
        record_id = txtfile.split(".")[0]
        prev_time = 0.0
        tt = [0.0]
        vals = [np.zeros(n_params, dtype=np.float32)]
        mask = [np.zeros(n_params, dtype=np.float32)]
        nobs = [np.zeros(n_params, dtype=np.float32)]

        with open(os.path.join(set_a_dir, txtfile), "r") as f:
            for line in f.readlines()[1:]:
                t_str, param, val_str = line.split(",")
                t_hr = float(t_str.split(":")[0]) + float(t_str.split(":")[1]) / 60.0
                t_q = round(t_hr / QUANTIZATION) * QUANTIZATION
                if t_q != prev_time:
                    tt.append(t_q)
                    vals.append(np.zeros(n_params, dtype=np.float32))
                    mask.append(np.zeros(n_params, dtype=np.float32))
                    nobs.append(np.zeros(n_params, dtype=np.float32))
                    prev_time = t_q
                if param in PARAMS_DICT:
                    pidx = PARAMS_DICT[param]
                    v = float(val_str)
                    cnt = nobs[-1][pidx]
                    if cnt > 0:
                        vals[-1][pidx] = (vals[-1][pidx] * cnt + v) / (cnt + 1.0)
                    else:
                        vals[-1][pidx] = v
                    mask[-1][pidx] = 1.0
                    nobs[-1][pidx] = cnt + 1.0

        tt_arr = np.array(tt, dtype=np.float32)
        vals_arr = np.stack(vals, axis=0)
        mask_arr = np.stack(mask, axis=0)
        label = outcomes[record_id]
        patients.append((record_id, tt_arr, vals_arr, mask_arr, label))

    torch.save(patients, cache_path)
    return patients


def _compute_train_stats(
    records: List[Tuple],
) -> Tuple[np.ndarray, np.ndarray]:
    n_features = len(PARAMS)
    data_min = np.full(n_features, np.inf, dtype=np.float64)
    data_max = np.full(n_features, -np.inf, dtype=np.float64)

    for _, _, vals, mask, _ in records:
        for i in range(n_features):
            obs = vals[:, i][mask[:, i] > 0.5]
            if len(obs) > 0:
                data_min[i] = min(data_min[i], float(np.min(obs)))
                data_max[i] = max(data_max[i], float(np.max(obs)))

    data_min = np.where(np.isfinite(data_min), data_min, 0.0)
    data_max = np.where(np.isfinite(data_max), data_max, 1.0)
    span = data_max - data_min
    span[span <= 1e-6] = 1.0
    return data_min.astype(np.float32), span.astype(np.float32)


class PhysioNetDataset(Dataset):
    def __init__(
        self,
        records: List[Tuple],
        data_min: np.ndarray,
        data_span: np.ndarray,
        dt_scale: float = 1.0,
    ):
        self.records = records
        self.data_min = data_min
        self.data_span = data_span
        self.dt_scale = float(dt_scale)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        _, tt, vals, mask, label = self.records[idx]
        normed = ((vals - self.data_min) / self.data_span) * mask
        normed = np.clip(normed, -10.0, 10.0).astype(np.float32)
        dt = np.zeros_like(tt, dtype=np.float32)
        if len(tt) > 1:
            dt[1:] = np.maximum(tt[1:] - tt[:-1], 1e-6) * self.dt_scale
        return {
            "x": torch.from_numpy(normed),
            "dt": torch.from_numpy(dt),
            "obs_mask": torch.from_numpy(mask.astype(np.float32)),
            "y": torch.tensor(label, dtype=torch.long),
        }


def physionet_collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Pad variable-length ICU sequences to max length in batch."""
    bsz = len(batch)
    max_len = max(item["x"].shape[0] for item in batch)
    dim = batch[0]["x"].shape[1]

    x_pad = torch.zeros((bsz, max_len, dim), dtype=torch.float32)
    dt_pad = torch.zeros((bsz, max_len), dtype=torch.float32)
    obs_mask_pad = torch.zeros((bsz, max_len, dim), dtype=torch.float32)
    step_mask_pad = torch.zeros((bsz, max_len), dtype=torch.float32)
    y_all = torch.zeros((bsz,), dtype=torch.long)

    for b, item in enumerate(batch):
        L = item["x"].shape[0]
        x_pad[b, :L] = item["x"]
        dt_pad[b, :L] = item["dt"]
        obs_mask_pad[b, :L] = item["obs_mask"]
        step_mask_pad[b, :L] = 1.0
        y_all[b] = item["y"]

    return {
        "x": x_pad,
        "dt": dt_pad,
        "obs_mask": obs_mask_pad,
        "step_mask": step_mask_pad,
        "y": y_all,
    }


def load_physionet_benchmark(root: str = PHYSIO_ROOT) -> Dict[str, PhysioNetDataset]:
    """Load canonical 80/20 PhysioNet 2012 splits + stratified validation holdout."""
    records = _parse_and_cache_physionet(root)

    # Exact canonical 80/20 test split (random_state=42)
    train_val, test_records = train_test_split(
        records, train_size=0.8, random_state=42, shuffle=True
    )
    tv_labels = [r[4] for r in train_val]
    train_records, val_records = train_test_split(
        train_val,
        test_size=0.15,
        random_state=42,
        shuffle=True,
        stratify=tv_labels,
    )

    data_min, data_span = _compute_train_stats(train_records)

    return {
        "train": PhysioNetDataset(train_records, data_min, data_span, dt_scale=1.0),
        "val": PhysioNetDataset(val_records, data_min, data_span, dt_scale=1.0),
        "test": PhysioNetDataset(test_records, data_min, data_span, dt_scale=1.0),
        "test_5x_finer": PhysioNetDataset(test_records, data_min, data_span, dt_scale=0.2),
        "test_5x_coarser": PhysioNetDataset(test_records, data_min, data_span, dt_scale=5.0),
    }
