"""Tier 3.3: 20-Species Atmospheric Pollution Kinetics (POLLU).

Matches reference_p2/stiff_neural_ode/POLLU/POLLU.jl and
reference_p2/stiff_pinn/polution_pinn/_utils.py to machine precision:
20 chemical species, 25 reactions over t in [0, 60] with canonical initial condition
u0[1]=0.2, u0[3]=0.04, u0[6]=0.1, u0[7]=0.3, u0[8]=0.01, u0[16]=0.007 (0-indexed).

Properties:
- Intrinsic stiffness kappa_J >= 1e6 (radical sink k19 = 4.44e11, O(3P) k15 = 4.8e6).
- Species concentrations span 15+ orders of magnitude (3e-17 to 0.3), integrated via
  Radau with exact analytic Jacobian and tight tolerances (rtol=1e-9, atol=1e-22).
- Multi-IC multiplicative perturbations around canonical u0, irregular multi-scale dt
  spanning [1e-4, 1e1], true open-loop rollout evaluating mean & worst-species NRMSE
  across all 20 species plus zero-shot 2x and 5x coarser step-size shifts.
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

POLLU_CACHE_PATH = os.path.join(P2_DATA_DIR, "pollu_stiff.npz")
POLLU_T_END = 60.0
POLLU_T_NOMINAL = 48

# Exact 25 reaction rate constants from POLLU.jl and polution_pinn/_utils.py
POLLU_K = np.array(
    [
        0.35e0,
        0.266e2,
        0.123e5,
        0.86e-3,
        0.82e-3,
        0.15e5,
        0.13e-3,
        0.24e5,
        0.165e5,
        0.9e4,
        0.22e-1,
        0.12e5,
        0.188e1,
        0.163e5,
        0.48e7,
        0.35e-3,
        0.175e-1,
        0.1e9,
        0.444e12,
        0.124e4,
        0.21e1,
        0.578e1,
        0.474e-1,
        0.178e4,
        0.312e1,
    ],
    dtype=np.float64,
)

# Canonical 0-indexed initial state from POLLU.jl (1-indexed: 2, 4, 7, 8, 9, 17)
POLLU_U0_CANONICAL = np.zeros(20, dtype=np.float64)
POLLU_U0_CANONICAL[1] = 0.2
POLLU_U0_CANONICAL[3] = 0.04
POLLU_U0_CANONICAL[6] = 0.1
POLLU_U0_CANONICAL[7] = 0.3
POLLU_U0_CANONICAL[8] = 0.01
POLLU_U0_CANONICAL[16] = 0.007

_NONZERO_IC_IDX = np.array([1, 3, 6, 7, 8, 16], dtype=np.int64)


def pollu_rhs(t: float, y: np.ndarray) -> np.ndarray:
    K = POLLU_K
    r0 = K[0] * y[0]
    r1 = K[1] * y[1] * y[3]
    r2 = K[2] * y[4] * y[1]
    r3 = K[3] * y[6]
    r4 = K[4] * y[6]
    r5 = K[5] * y[6] * y[5]
    r6 = K[6] * y[8]
    r7 = K[7] * y[8] * y[5]
    r8 = K[8] * y[10] * y[1]
    r9 = K[9] * y[10] * y[0]
    r10 = K[10] * y[12]
    r11 = K[11] * y[9] * y[1]
    r12 = K[12] * y[13]
    r13 = K[13] * y[0] * y[5]
    r14 = K[14] * y[2]
    r15 = K[15] * y[3]
    r16 = K[16] * y[3]
    r17 = K[17] * y[15]
    r18 = K[18] * y[15]
    r19 = K[19] * y[16] * y[5]
    r20 = K[20] * y[18]
    r21 = K[21] * y[18]
    r22 = K[22] * y[0] * y[3]
    r23 = K[23] * y[18] * y[0]
    r24 = K[24] * y[19]

    dy = np.empty(20, dtype=np.float64)
    dy[0] = -r0 - r9 - r13 - r22 - r23 + r1 + r2 + r8 + r10 + r11 + r21 + r24
    dy[1] = -r1 - r2 - r8 - r11 + r0 + r20
    dy[2] = -r14 + r0 + r16 + r18 + r21
    dy[3] = -r1 - r15 - r16 - r22 + r14
    dy[4] = -r2 + 2.0 * r3 + r5 + r6 + r12 + r19
    dy[5] = -r5 - r7 - r13 - r19 + r2 + 2.0 * r17
    dy[6] = -r3 - r4 - r5 + r12
    dy[7] = r3 + r4 + r5 + r6
    dy[8] = -r6 - r7
    dy[9] = -r11 + r6 + r8
    dy[10] = -r8 - r9 + r7 + r10
    dy[11] = r8
    dy[12] = -r10 + r9
    dy[13] = -r12 + r11
    dy[14] = r13
    dy[15] = -r17 - r18 + r15
    dy[16] = -r19
    dy[17] = r19
    dy[18] = -r20 - r21 - r23 + r22 + r24
    dy[19] = -r24 + r23
    return dy


# Exact stoichiometric matrix S (20 x 25) and reactant pairs for analytic Jacobian
def _build_pollu_stoich() -> np.ndarray:
    S = np.zeros((20, 25), dtype=np.float64)
    # Row 0
    for j, c in [(0, -1), (9, -1), (13, -1), (22, -1), (23, -1), (1, 1), (2, 1), (8, 1), (10, 1), (11, 1), (21, 1), (24, 1)]:
        S[0, j] = c
    for j, c in [(1, -1), (2, -1), (8, -1), (11, -1), (0, 1), (20, 1)]:
        S[1, j] = c
    for j, c in [(14, -1), (0, 1), (16, 1), (18, 1), (21, 1)]:
        S[2, j] = c
    for j, c in [(1, -1), (15, -1), (16, -1), (22, -1), (14, 1)]:
        S[3, j] = c
    for j, c in [(2, -1), (3, 2), (5, 1), (6, 1), (12, 1), (19, 1)]:
        S[4, j] = c
    for j, c in [(5, -1), (7, -1), (13, -1), (19, -1), (2, 1), (17, 2)]:
        S[5, j] = c
    for j, c in [(3, -1), (4, -1), (5, -1), (12, 1)]:
        S[6, j] = c
    for j, c in [(3, 1), (4, 1), (5, 1), (6, 1)]:
        S[7, j] = c
    for j, c in [(6, -1), (7, -1)]:
        S[8, j] = c
    for j, c in [(11, -1), (6, 1), (8, 1)]:
        S[9, j] = c
    for j, c in [(8, -1), (9, -1), (7, 1), (10, 1)]:
        S[10, j] = c
    S[11, 8] = 1.0
    S[12, 10] = -1.0
    S[12, 9] = 1.0
    S[13, 12] = -1.0
    S[13, 11] = 1.0
    S[14, 13] = 1.0
    S[15, 17] = -1.0
    S[15, 18] = -1.0
    S[15, 15] = 1.0
    S[16, 19] = -1.0
    S[17, 19] = 1.0
    for j, c in [(20, -1), (21, -1), (23, -1), (22, 1), (24, 1)]:
        S[18, j] = c
    S[19, 24] = -1.0
    S[19, 23] = 1.0
    return S


_POLLU_S = _build_pollu_stoich()
# Reactant indices per reaction: (i1, i2) where i2 = -1 means unimolecular K[r]*y[i1]
_POLLU_REACTANTS = (
    (0, -1),
    (1, 3),
    (4, 1),
    (6, -1),
    (6, -1),
    (6, 5),
    (8, -1),
    (8, 5),
    (10, 1),
    (10, 0),
    (12, -1),
    (9, 1),
    (13, -1),
    (0, 5),
    (2, -1),
    (3, -1),
    (3, -1),
    (15, -1),
    (15, -1),
    (16, 5),
    (18, -1),
    (18, -1),
    (0, 3),
    (18, 0),
    (19, -1),
)


def pollu_jac(t: float, y: np.ndarray) -> np.ndarray:
    """Exact analytic 20x20 Jacobian J = S @ (dr/dy)."""
    dr_dy = np.zeros((25, 20), dtype=np.float64)
    for r_idx, (i1, i2) in enumerate(_POLLU_REACTANTS):
        k = POLLU_K[r_idx]
        if i2 < 0:
            dr_dy[r_idx, i1] += k
        else:
            dr_dy[r_idx, i1] += k * y[i2]
            dr_dy[r_idx, i2] += k * y[i1]
    return _POLLU_S @ dr_dy


def _sample_pollu_grid(rng: np.random.Generator, n_steps: int) -> np.ndarray:
    """Sample multi-scale irregular grid over [0, 60] capturing early [1e-4, 1] and macro [1, 60]."""
    # Log-irregular over [1e-4, 60.0] smoothly spans dt in [1e-4, ~15]
    return sample_log_irregular_grid(rng, n_steps, 1.0e-4, POLLU_T_END, min_log_gap=0.02)


def _solve_one_pollu(
    args: Tuple[np.ndarray, Tuple[np.ndarray, ...]]
) -> Tuple[np.ndarray, ...]:
    y0, t_grids = args
    sol = solve_ivp(
        pollu_rhs,
        (0.0, POLLU_T_END),
        y0,
        method="Radau",
        jac=pollu_jac,
        rtol=1e-9,
        atol=1e-22,
        dense_output=True,
    )
    if not sol.success:
        raise RuntimeError(f"POLLU Radau failed: {sol.message}")
    outs = []
    for tg in t_grids:
        arr = sol.sol(tg).T
        arr[0] = y0
        outs.append(np.clip(arr, 0.0, None))
    return tuple(outs)


def _sample_pollu_ics(rng: np.random.Generator, n: int) -> np.ndarray:
    """Multiplicatively perturb the 6 non-zero initial species around POLLU canonical IC."""
    ics = np.zeros((n, 20), dtype=np.float64)
    factors = rng.uniform(0.65, 1.35, size=(n, len(_NONZERO_IC_IDX)))
    ics[:, _NONZERO_IC_IDX] = POLLU_U0_CANONICAL[_NONZERO_IC_IDX][None, :] * factors
    return ics


def generate_pollu_splits(seed: int = 202603) -> Dict[str, StiffRolloutDataset]:
    rng = np.random.default_rng(seed)
    n_train, n_val, n_test = 256, 64, 96

    train_ics = _sample_pollu_ics(rng, n_train)
    val_ics = _sample_pollu_ics(rng, n_val)
    test_ics = _sample_pollu_ics(rng, n_test)
    # Anchor test sample 0 at exact canonical POLLU.jl initial condition
    test_ics[0] = POLLU_U0_CANONICAL.copy()

    t_train = np.stack([_sample_pollu_grid(rng, POLLU_T_NOMINAL) for _ in range(n_train)], axis=0)
    t_val = np.stack([_sample_pollu_grid(rng, POLLU_T_NOMINAL) for _ in range(n_val)], axis=0)
    t_test = np.stack([_sample_pollu_grid(rng, POLLU_T_NOMINAL) for _ in range(n_test)], axis=0)
    t_dt2x = np.stack([_sample_pollu_grid(rng, 25) for _ in range(n_test)], axis=0)
    t_dt5x = np.stack([_sample_pollu_grid(rng, 12) for _ in range(n_test)], axis=0)

    with ProcessPoolExecutor(max_workers=4) as ex:
        train_res = list(
            ex.map(_solve_one_pollu, [(train_ics[i], (t_train[i],)) for i in range(n_train)])
        )
        val_res = list(
            ex.map(_solve_one_pollu, [(val_ics[i], (t_val[i],)) for i in range(n_val)])
        )
        test_res = list(
            ex.map(
                _solve_one_pollu,
                [(test_ics[i], (t_test[i], t_dt2x[i], t_dt5x[i])) for i in range(n_test)],
            )
        )

    y_train = np.stack([r[0] for r in train_res], axis=0)
    y_val = np.stack([r[0] for r in val_res], axis=0)
    y_test = np.stack([r[0] for r in test_res], axis=0)
    y_dt2x = np.stack([r[1] for r in test_res], axis=0)
    y_dt5x = np.stack([r[2] for r in test_res], axis=0)

    # Fit float64 per-species standardization strictly on train split
    mean = np.mean(y_train.reshape(-1, 20), axis=0)
    std = np.maximum(np.std(y_train.reshape(-1, 20), axis=0), 1e-30)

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


def load_pollu_benchmark() -> Dict[str, StiffRolloutDataset]:
    if os.path.isfile(POLLU_CACHE_PATH):
        return load_split_dict_npz(POLLU_CACHE_PATH)
    splits = generate_pollu_splits()
    save_split_dict_npz(POLLU_CACHE_PATH, splits)
    return splits
