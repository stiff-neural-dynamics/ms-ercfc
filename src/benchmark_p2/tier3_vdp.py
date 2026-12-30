"""Tier 3.1: Stiff Van der Pol Relaxation Oscillator (mu=100 nominal, mu=1000 stress split).

Exact slow-time Liénard representation of x'' - mu * (1 - x^2) * x' + x = 0 with clock
tau = 10 * t / mu:
    dx/dtau = (mu^2 / 10) * (x - x^3 / 3 - w)
    dw/dtau = x / 10

Properties:
- Exact coordinate transformation of canonical Van der Pol with bounded O(1) states
  (x in [-2, 2], w in [-2/3, 2/3]) and invariant slow period ~16.14 across all mu >> 1.
- Exact Jacobian stiffness ratio kappa_J = |lambda_fast / lambda_slow| ~ 9 * mu^2:
  kappa_J ~ 9e4 for mu = 100 and kappa_J ~ 9e6 for mu = 1000.
- Multi-IC trajectories initialized at random limit-cycle phases plus off-manifold radial
  perturbations so every trajectory exhibits both an initial boundary-layer collapse and
  state-dependent relaxation jumps over tau in [0, 20.0].
- State-independent multi-scale burst/gap irregular dt schedules plus zero-shot mu=1000,
  2x coarser, 5x coarser, and 5x finer test splits on identical test ICs.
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
    sample_multiscale_grid,
    save_split_dict_npz,
)

VDP_CACHE_PATH = os.path.join(P2_DATA_DIR, "vdp_stiff.npz")
VDP_T_END = 20.0
VDP_T_NOMINAL = 64


def vdp_lienard_rhs(t: float, y: np.ndarray, mu: float = 100.0) -> np.ndarray:
    x, w = float(y[0]), float(y[1])
    c = (mu * mu) / 10.0
    return np.array([c * (x - (x * x * x) / 3.0 - w), 0.1 * x], dtype=np.float64)


def vdp_lienard_jac(t: float, y: np.ndarray, mu: float = 100.0) -> np.ndarray:
    x = float(y[0])
    c = (mu * mu) / 10.0
    return np.array([[c * (1.0 - x * x), -c], [0.1, 0.0]], dtype=np.float64)


def _solve_one_vdp(args: Tuple[np.ndarray, float, Tuple[np.ndarray, ...]]) -> Tuple[np.ndarray, ...]:
    y0, mu, t_grids = args
    sol = solve_ivp(
        lambda t, y: vdp_lienard_rhs(t, y, mu=mu),
        (0.0, VDP_T_END),
        y0,
        method="Radau",
        jac=lambda t, y: vdp_lienard_jac(t, y, mu=mu),
        rtol=1e-8,
        atol=1e-10,
        dense_output=True,
    )
    if not sol.success:
        raise RuntimeError(f"VDP Radau failed for mu={mu}, y0={y0}: {sol.message}")
    return tuple(sol.sol(tg).T for tg in t_grids)


def _sample_vdp_ics(rng: np.random.Generator, n: int, mu_ref: float = 100.0) -> np.ndarray:
    """Sample diverse multi-ICs: random limit-cycle phase + off-manifold radial perturbation."""
    # Single reference limit-cycle trajectory on [0, 35.0] after settling
    sol_lc = solve_ivp(
        lambda t, y: vdp_lienard_rhs(t, y, mu=mu_ref),
        (0.0, 35.0),
        np.array([2.0, 2.0 - 8.0 / 3.0], dtype=np.float64),
        method="Radau",
        jac=lambda t, y: vdp_lienard_jac(t, y, mu=mu_ref),
        rtol=1e-9,
        atol=1e-11,
        dense_output=True,
    )
    phases = rng.uniform(16.5, 32.8, size=n)
    base_ics = sol_lc.sol(phases).T  # (n, 2)
    # Off-manifold perturbations inducing fast O(1/mu^2) initial boundary-layer relaxation
    dx = rng.uniform(-0.35, 0.35, size=n)
    dw = rng.uniform(-0.20, 0.20, size=n)
    ics = base_ics.copy()
    ics[:, 0] = np.clip(ics[:, 0] + dx, -2.3, 2.3)
    ics[:, 1] = np.clip(ics[:, 1] + dw, -0.85, 0.85)
    return ics


def generate_vdp_splits(seed: int = 202601) -> Dict[str, StiffRolloutDataset]:
    rng = np.random.default_rng(seed)
    n_train, n_val, n_test = 320, 64, 128

    train_ics = _sample_vdp_ics(rng, n_train, mu_ref=100.0)
    val_ics = _sample_vdp_ics(rng, n_val, mu_ref=100.0)
    test_ics = _sample_vdp_ics(rng, n_test, mu_ref=100.0)
    # Anchor test sample 0 at exact canonical fold approach (2.0, -2/3)
    test_ics[0] = np.array([2.0, 2.0 - 8.0 / 3.0], dtype=np.float64)

    t_train = np.stack(
        [sample_multiscale_grid(rng, VDP_T_NOMINAL, VDP_T_END, -3.0, 0.4) for _ in range(n_train)],
        axis=0,
    )
    t_val = np.stack(
        [sample_multiscale_grid(rng, VDP_T_NOMINAL, VDP_T_END, -3.0, 0.4) for _ in range(n_val)],
        axis=0,
    )
    t_test = np.stack(
        [sample_multiscale_grid(rng, VDP_T_NOMINAL, VDP_T_END, -3.0, 0.4) for _ in range(n_test)],
        axis=0,
    )
    # Zero-shot step-size shift grids evaluated on identical test trajectories
    t_dt2x = np.stack(
        [sample_multiscale_grid(rng, 32, VDP_T_END, -2.7, 0.7) for _ in range(n_test)],
        axis=0,
    )
    t_dt5x = np.stack(
        [sample_multiscale_grid(rng, 14, VDP_T_END, -2.3, 1.0) for _ in range(n_test)],
        axis=0,
    )
    t_dt02x = np.stack(
        [sample_multiscale_grid(rng, 256, VDP_T_END, -3.7, -0.3) for _ in range(n_test)],
        axis=0,
    )

    with ProcessPoolExecutor(max_workers=4) as ex:
        train_res = list(
            ex.map(_solve_one_vdp, [(train_ics[i], 100.0, (t_train[i],)) for i in range(n_train)])
        )
        val_res = list(
            ex.map(_solve_one_vdp, [(val_ics[i], 100.0, (t_val[i],)) for i in range(n_val)])
        )
        test_res = list(
            ex.map(
                _solve_one_vdp,
                [
                    (test_ics[i], 100.0, (t_test[i], t_dt2x[i], t_dt5x[i], t_dt02x[i]))
                    for i in range(n_test)
                ],
            )
        )
        mu1000_res = list(
            ex.map(_solve_one_vdp, [(test_ics[i], 1000.0, (t_test[i],)) for i in range(n_test)])
        )

    y_train = np.stack([r[0] for r in train_res], axis=0)
    y_val = np.stack([r[0] for r in val_res], axis=0)
    y_test = np.stack([r[0] for r in test_res], axis=0)
    y_dt2x = np.stack([r[1] for r in test_res], axis=0)
    y_dt5x = np.stack([r[2] for r in test_res], axis=0)
    y_dt02x = np.stack([r[3] for r in test_res], axis=0)
    y_mu1000 = np.stack([r[0] for r in mu1000_res], axis=0)

    # Fit per-channel normalization strictly on train split
    mean = np.mean(y_train.reshape(-1, 2), axis=0)
    std = np.maximum(np.std(y_train.reshape(-1, 2), axis=0), 1e-12)

    def _wrap(y_raw: np.ndarray, t_arr: np.ndarray) -> StiffRolloutDataset:
        x, dt, y_norm = build_autonomous_inputs(y_raw, t_arr, mean, std)
        return StiffRolloutDataset(x=x, dt=dt, y=y_norm, y_raw=y_raw, t=t_arr, mean=mean, std=std)

    return {
        "train": _wrap(y_train, t_train),
        "val": _wrap(y_val, t_val),
        "test": _wrap(y_test, t_test),
        "test_mu1000": _wrap(y_mu1000, t_test),
        "test_dt2x": _wrap(y_dt2x, t_dt2x),
        "test_dt5x": _wrap(y_dt5x, t_dt5x),
        "test_dt02x": _wrap(y_dt02x, t_dt02x),
    }


def load_vdp_benchmark() -> Dict[str, StiffRolloutDataset]:
    if os.path.isfile(VDP_CACHE_PATH):
        return load_split_dict_npz(VDP_CACHE_PATH)
    splits = generate_vdp_splits()
    save_split_dict_npz(VDP_CACHE_PATH, splits)
    return splits
