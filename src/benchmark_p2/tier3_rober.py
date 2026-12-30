"""Tier 3.2: Robertson Stiff Chemical Kinetics (matching reference_p2/stiff_neural_ode/ROBER/ROBER.jl).

Exact Robertson system (k1 = 0.04, k2 = 3e7, k3 = 1e4):
    dy1/dt = -k1 * y1 + k3 * y2 * y3
    dy2/dt =  k1 * y1 - k3 * y2 * y3 - k2 * y2^2
    dy3/dt =  k2 * y2^2

Properties:
- Exact mass conservation: y1(t) + y2(t) + y3(t) = 1.0 identically along every trajectory.
- Extreme intrinsic stiffness kappa_J ~ 1e7 - 5e8 and trace intermediate species y2 ~ O(1e-5).
- Multi-IC simplex perturbations around canonical (1, 0, 0) spanning t in [1e-5, 1e5] with
  log-irregular multi-scale dt spanning ~10 orders of magnitude within each trajectory.
- True open-loop rollout evaluating mean per-species NRMSE, explicit trace y2 NRMSE,
  mass-conservation error |sum(y_hat) - 1|, and zero-shot 2x/5x coarser step-size shifts.
"""

from concurrent.futures import ProcessPoolExecutor
import os
from typing import Dict, Tuple
import numpy as np
from scipy.integrate import solve_ivp

from src.benchmark_p2.dataset import (
    P2_DATA_DIR,
    StiffRolloutDataset,
    build_autonomous_inputs,
    load_split_dict_npz,
    sample_log_irregular_grid,
    save_split_dict_npz,
)

ROBER_CACHE_PATH = os.path.join(P2_DATA_DIR, "rober_stiff.npz")
ROBER_K = (0.04, 3.0e7, 1.0e4)
ROBER_T_MIN = 1.0e-5
ROBER_T_MAX = 1.0e5
ROBER_T_NOMINAL = 50


def rober_rhs(t: float, y: np.ndarray) -> np.ndarray:
    k1, k2, k3 = ROBER_K
    y1, y2, y3 = float(y[0]), float(y[1]), float(y[2])
    r1 = k1 * y1
    r2 = k2 * y2 * y2
    r3 = k3 * y2 * y3
    return np.array([-r1 + r3, r1 - r3 - r2, r2], dtype=np.float64)


def rober_jac(t: float, y: np.ndarray) -> np.ndarray:
    k1, k2, k3 = ROBER_K
    y2, y3 = float(y[1]), float(y[2])
    return np.array(
        [
            [-k1, k3 * y3, k3 * y2],
            [k1, -k3 * y3 - 2.0 * k2 * y2, -k3 * y2],
            [0.0, 2.0 * k2 * y2, 0.0],
        ],
        dtype=np.float64,
    )


def _solve_one_rober(
    args: Tuple[np.ndarray, Tuple[np.ndarray, ...]]
) -> Tuple[np.ndarray, ...]:
    y0, t_grids = args
    sol = solve_ivp(
        rober_rhs,
        (0.0, ROBER_T_MAX),
        y0,
        method="Radau",
        jac=rober_jac,
        rtol=1e-9,
        atol=np.array([1e-12, 1e-15, 1e-12], dtype=np.float64),
        dense_output=True,
    )
    if not sol.success:
        raise RuntimeError(f"ROBER Radau failed for y0={y0}: {sol.message}")
    outs = []
    for tg in t_grids:
        arr = sol.sol(tg).T
        arr[0] = y0
        outs.append(np.clip(arr, 0.0, None))
    return tuple(outs)


def _sample_rober_ics(rng: np.random.Generator, n: int) -> np.ndarray:
    """Sample unit-mass perturbations around canonical (1, 0, 0) preserving sum(y) = 1."""
    # Bias density slightly toward canonical y1 ~ 1 while covering [0.70, 1.00]
    y1 = rng.uniform(0.70, 1.00, size=n)
    y2 = rng.uniform(0.0, 1.5e-5, size=n)
    # Ensure exact unit mass y1 + y2 + y3 = 1 with y3 >= 0
    y1 = np.minimum(y1, 1.0 - y2)
    y3 = 1.0 - y1 - y2
    return np.stack([y1, y2, y3], axis=1).astype(np.float64)


def generate_rober_splits(seed: int = 202602) -> Dict[str, StiffRolloutDataset]:
    rng = np.random.default_rng(seed)
    n_train, n_val, n_test = 320, 64, 128

    train_ics = _sample_rober_ics(rng, n_train)
    val_ics = _sample_rober_ics(rng, n_val)
    test_ics = _sample_rober_ics(rng, n_test)
    # Anchor test sample 0 at exact canonical (1, 0, 0) from ROBER.jl
    test_ics[0] = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    t_train = np.stack(
        [sample_log_irregular_grid(rng, ROBER_T_NOMINAL, ROBER_T_MIN, ROBER_T_MAX) for _ in range(n_train)],
        axis=0,
    )
    t_val = np.stack(
        [sample_log_irregular_grid(rng, ROBER_T_NOMINAL, ROBER_T_MIN, ROBER_T_MAX) for _ in range(n_val)],
        axis=0,
    )
    t_test = np.stack(
        [sample_log_irregular_grid(rng, ROBER_T_NOMINAL, ROBER_T_MIN, ROBER_T_MAX) for _ in range(n_test)],
        axis=0,
    )
    t_dt2x = np.stack(
        [sample_log_irregular_grid(rng, 26, ROBER_T_MIN, ROBER_T_MAX) for _ in range(n_test)],
        axis=0,
    )
    t_dt5x = np.stack(
        [sample_log_irregular_grid(rng, 12, ROBER_T_MIN, ROBER_T_MAX) for _ in range(n_test)],
        axis=0,
    )

    with ProcessPoolExecutor(max_workers=4) as ex:
        train_res = list(
            ex.map(_solve_one_rober, [(train_ics[i], (t_train[i],)) for i in range(n_train)])
        )
        val_res = list(
            ex.map(_solve_one_rober, [(val_ics[i], (t_val[i],)) for i in range(n_val)])
        )
        test_res = list(
            ex.map(
                _solve_one_rober,
                [(test_ics[i], (t_test[i], t_dt2x[i], t_dt5x[i])) for i in range(n_test)],
            )
        )

    y_train = np.stack([r[0] for r in train_res], axis=0)
    y_val = np.stack([r[0] for r in val_res], axis=0)
    y_test = np.stack([r[0] for r in test_res], axis=0)
    y_dt2x = np.stack([r[1] for r in test_res], axis=0)
    y_dt5x = np.stack([r[2] for r in test_res], axis=0)

    # Per-species standardization in float64 strictly from train split (balances trace y2 ~ 1e-5)
    mean = np.mean(y_train.reshape(-1, 3), axis=0)
    std = np.maximum(np.std(y_train.reshape(-1, 3), axis=0), 1e-30)

    def _wrap(y_raw: np.ndarray, t_arr: np.ndarray) -> StiffRolloutDataset:
        x, dt, y_norm = build_autonomous_inputs(y_raw, t_arr, mean, std)
        return StiffRolloutDataset(x=x, dt=dt, y=y_norm, y_raw=y_raw, t=t_arr, mean=mean, std=std)

    return {
        "train": _wrap(y_train, t_train),
        "val": _wrap(y_val, t_val),
        "test": _wrap(y_test, t_test),
        "test_dt2x": _wrap(y_dt2x, t_dt2x),
        "test_dt5x": _wrap(y_dt5x, t_dt5x),
    }


def load_rober_benchmark() -> Dict[str, StiffRolloutDataset]:
    if os.path.isfile(ROBER_CACHE_PATH):
        return load_split_dict_npz(ROBER_CACHE_PATH)
    splits = generate_rober_splits()
    save_split_dict_npz(ROBER_CACHE_PATH, splits)
    return splits
