"""Tier 3.4: Externally Forced Stiff Hodgkin-Huxley 4D Spiking Neuron.

Canonical squid-axon Hodgkin-Huxley model (V, m, h, n) driven by irregular
external current pulse trains I_ext(t) over t in [0, 50] ms:
    C_m * dV/dt = I_ext(t) - g_Na * m^3 * h * (V - E_Na) - g_K * n^4 * (V - E_K) - g_L * (V - E_L)
    dm/dt = alpha_m(V)*(1 - m) - beta_m(V)*m
    dh/dt = alpha_h(V)*(1 - h) - beta_h(V)*h
    dn/dt = alpha_n(V)*(1 - n) - beta_n(V)*n

Properties:
- Intrinsic stiffness kappa_J ~ 1e3 - 1e5 during rapid Na+ action-potential upstrokes vs
  slow K+ / inactivation recovery.
- Causal piecewise-constant external forcing I_ext held on each irregular interval (t_{k-1}, t_k],
  with pulse edges embedded in the irregular multi-scale timestamp schedule (dt in [0.02, 3.0] ms)
  so every pulse is 100% causally observable with zero aliasing.
- Evaluates mean per-state NRMSE, voltage NRMSE, spike F1, spike peak voltage MAE (mV),
  spike timing MAE (ms), and zero-shot coarser step-size shift.
"""

from concurrent.futures import ProcessPoolExecutor
import os
from typing import Dict, List, Tuple
import numpy as np
from scipy.integrate import solve_ivp

from src.benchmark_p2.dataset import (
    P2_DATA_DIR,
    StiffRolloutDataset,
    load_split_dict_npz,
    save_split_dict_npz,
)

HH_CACHE_PATH = os.path.join(P2_DATA_DIR, "hh_stiff_forced.npz")
HH_T_END = 50.0
HH_T_NOMINAL = 80
HH_T_COARSE = 44


def _vtrap(x: float, y: float) -> float:
    z = x / y
    if abs(z) < 1e-6:
        return y * (1.0 - 0.5 * z + (z * z) / 12.0)
    return x / float(np.expm1(z))


def hh_rates(V: float) -> Tuple[float, float, float, float, float, float]:
    am = 0.1 * _vtrap(-(V + 40.0), 10.0)
    bm = 4.0 * float(np.exp(-(V + 65.0) / 18.0))
    ah = 0.07 * float(np.exp(-(V + 65.0) / 20.0))
    bh = 1.0 / (1.0 + float(np.exp(-(V + 35.0) / 10.0)))
    an = 0.01 * _vtrap(-(V + 55.0), 10.0)
    bn = 0.125 * float(np.exp(-(V + 65.0) / 80.0))
    return am, bm, ah, bh, an, bn


def hh_rhs(t: float, y: np.ndarray, I_ext: float) -> np.ndarray:
    V, m, h, n = float(y[0]), float(y[1]), float(y[2]), float(y[3])
    am, bm, ah, bh, an, bn = hh_rates(V)
    i_na = 120.0 * (m * m * m) * h * (V - 50.0)
    i_k = 36.0 * (n * n * n * n) * (V + 77.0)
    i_l = 0.3 * (V + 54.387)
    dV = I_ext - i_na - i_k - i_l
    dm = am * (1.0 - m) - bm * m
    dh = ah * (1.0 - h) - bh * h
    dn = an * (1.0 - n) - bn * n
    return np.array([dV, dm, dh, dn], dtype=np.float64)


def hh_equilibrium(V: float) -> np.ndarray:
    am, bm, ah, bh, an, bn = hh_rates(V)
    return np.array(
        [V, am / (am + bm), ah / (ah + bh), an / (an + bn)], dtype=np.float64
    )


def _sample_pulse_train(
    rng: np.random.Generator,
) -> List[Tuple[float, float, float]]:
    """Sample 2 to 4 non-overlapping rectangular current pulses (t_start, t_end, amp) in [0, 50] ms."""
    n_pulses = int(rng.integers(2, 5))
    # Divide [2.0, 46.0] into n_pulses slots so pulses are well-separated and irregular
    edges = np.linspace(2.0, 46.0, n_pulses + 1)
    pulses: List[Tuple[float, float, float]] = []
    for j in range(n_pulses):
        slot_lo = edges[j] + 0.5
        slot_hi = edges[j + 1] - 0.5
        dur = float(rng.uniform(1.8, min(7.5, max(2.2, (slot_hi - slot_lo) * 0.72))))
        t_start = float(rng.uniform(slot_lo, max(slot_lo + 0.1, slot_hi - dur)))
        t_end = min(slot_hi, t_start + dur)
        amp = float(rng.uniform(7.5, 26.0))
        pulses.append((t_start, t_end, amp))
    return pulses


def _eval_pulses(t: float, pulses: List[Tuple[float, float, float]]) -> float:
    for ts, te, amp in pulses:
        if ts <= t < te:
            return amp
    return 0.0


def _sample_hh_grid_with_edges(
    rng: np.random.Generator,
    pulses: List[Tuple[float, float, float]],
    n_steps: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct irregular multi-scale timestamps containing all pulse edges plus bursts & gaps.

    Returns:
        t: (n_steps,) sorted timestamps from 0.0 to HH_T_END
        I_step: (n_steps,) piecewise-constant forcing current held on interval (t_{k-1}, t_k]
                (with I_step[0] = _eval_pulses(0.0)).
    """
    anchors = [0.0, HH_T_END]
    for ts, te, _ in pulses:
        anchors.append(ts)
        anchors.append(te)
    anchors = sorted(set(anchors))
    n_extra = max(n_steps - len(anchors), 4)

    # Sample irregular multi-scale extra points: mixture of micro-bursts & global irregular points
    extras: List[float] = []
    while len(extras) < n_extra:
        if rng.random() < 0.50 and (n_extra - len(extras)) >= 3:
            # Micro-burst of 3-5 steps with dt in [0.02, 0.15] ms
            center = float(rng.uniform(0.5, HH_T_END - 1.0))
            b_len = int(min(rng.integers(3, 6), n_extra - len(extras)))
            cur = center
            for _ in range(b_len):
                cur = min(HH_T_END - 0.01, cur + float(10.0 ** rng.uniform(-1.7, -0.8)))
                extras.append(cur)
        else:
            extras.append(float(rng.uniform(0.05, HH_T_END - 0.05)))

    pts = np.sort(np.asarray(anchors + extras[:n_extra], dtype=np.float64))
    # Enforce minimum spacing >= 0.015 ms while keeping exact endpoints & length n_steps
    for i in range(1, len(pts) - 1):
        if pts[i] - pts[i - 1] < 0.015:
            pts[i] = pts[i - 1] + 0.015
    pts[-1] = HH_T_END
    for i in range(len(pts) - 2, 0, -1):
        if pts[i + 1] - pts[i] < 0.015:
            pts[i] = pts[i + 1] - 0.015
    pts = np.sort(pts)
    pts[0] = 0.0
    pts[-1] = HH_T_END

    I_step = np.zeros(len(pts), dtype=np.float64)
    I_step[0] = _eval_pulses(0.0, pulses)
    for k in range(1, len(pts)):
        mid = 0.5 * (pts[k - 1] + pts[k])
        I_step[k] = _eval_pulses(mid, pulses)
    return pts, I_step


def _solve_hh_segmentwise(
    args: Tuple[np.ndarray, np.ndarray, np.ndarray]
) -> np.ndarray:
    """Solve 4D Hodgkin-Huxley exactly across piecewise-constant forcing intervals with Radau."""
    y0, t_grid, I_step = args
    T = len(t_grid)
    ys = np.empty((T, 4), dtype=np.float64)
    ys[0] = y0
    y_cur = y0.copy()

    # Merge consecutive intervals with identical constant I_ext to minimize solver restarts
    k = 1
    while k < T:
        I_val = float(I_step[k])
        t_start = float(t_grid[k - 1])
        j = k
        while j + 1 < T and abs(float(I_step[j + 1]) - I_val) < 1e-12:
            j += 1
        t_end = float(t_grid[j])
        t_eval = t_grid[k : j + 1]
        sol = solve_ivp(
            lambda t, y, Iv=I_val: hh_rhs(t, y, Iv),
            (t_start, t_end),
            y_cur,
            method="Radau",
            t_eval=t_eval,
            rtol=1e-8,
            atol=1e-10,
        )
        if not sol.success:
            raise RuntimeError(f"HH Radau failed on [{t_start}, {t_end}]: {sol.message}")
        ys[k : j + 1] = sol.y.T
        y_cur = sol.y[:, -1].copy()
        k = j + 1
    return ys


def _sample_hh_ics(rng: np.random.Generator, n: int) -> np.ndarray:
    vs = rng.uniform(-70.0, -60.0, size=n)
    ics = np.stack([hh_equilibrium(float(v)) for v in vs], axis=0)
    # Mild gating perturbation
    ics[:, 1:] = np.clip(ics[:, 1:] + rng.uniform(-0.03, 0.03, size=(n, 3)), 0.0, 1.0)
    return ics


def generate_hh_splits(seed: int = 202604) -> Dict[str, StiffRolloutDataset]:
    rng = np.random.default_rng(seed)
    n_train, n_val, n_test = 320, 64, 128

    train_ics = _sample_hh_ics(rng, n_train)
    val_ics = _sample_hh_ics(rng, n_val)
    test_ics = _sample_hh_ics(rng, n_test)
    test_ics[0] = hh_equilibrium(-65.0)

    train_pulses = [_sample_pulse_train(rng) for _ in range(n_train)]
    val_pulses = [_sample_pulse_train(rng) for _ in range(n_val)]
    test_pulses = [_sample_pulse_train(rng) for _ in range(n_test)]

    t_train, I_train = zip(*[_sample_hh_grid_with_edges(rng, p, HH_T_NOMINAL) for p in train_pulses])
    t_val, I_val = zip(*[_sample_hh_grid_with_edges(rng, p, HH_T_NOMINAL) for p in val_pulses])
    t_test, I_test = zip(*[_sample_hh_grid_with_edges(rng, p, HH_T_NOMINAL) for p in test_pulses])
    t_dt2x, I_dt2x = zip(*[_sample_hh_grid_with_edges(rng, p, HH_T_COARSE) for p in test_pulses])

    t_train = np.stack(t_train, axis=0)
    I_train = np.stack(I_train, axis=0)
    t_val = np.stack(t_val, axis=0)
    I_val = np.stack(I_val, axis=0)
    t_test = np.stack(t_test, axis=0)
    I_test = np.stack(I_test, axis=0)
    t_dt2x = np.stack(t_dt2x, axis=0)
    I_dt2x = np.stack(I_dt2x, axis=0)

    with ProcessPoolExecutor(max_workers=4) as ex:
        y_train = np.stack(
            list(ex.map(_solve_hh_segmentwise, [(train_ics[i], t_train[i], I_train[i]) for i in range(n_train)])),
            axis=0,
        )
        y_val = np.stack(
            list(ex.map(_solve_hh_segmentwise, [(val_ics[i], t_val[i], I_val[i]) for i in range(n_val)])),
            axis=0,
        )
        y_test = np.stack(
            list(ex.map(_solve_hh_segmentwise, [(test_ics[i], t_test[i], I_test[i]) for i in range(n_test)])),
            axis=0,
        )
        y_dt2x = np.stack(
            list(ex.map(_solve_hh_segmentwise, [(test_ics[i], t_dt2x[i], I_dt2x[i]) for i in range(n_test)])),
            axis=0,
        )

    # Train-only normalization for states (4) and external current I_ext (1)
    mean = np.mean(y_train.reshape(-1, 4), axis=0)
    std = np.maximum(np.std(y_train.reshape(-1, 4), axis=0), 1e-12)
    I_scale = max(float(np.std(I_train)), 1e-6)

    def _wrap_forced(y_raw: np.ndarray, t_arr: np.ndarray, I_arr: np.ndarray) -> StiffRolloutDataset:
        N, T, D = y_raw.shape
        y_norm = ((y_raw - mean[None, None, :]) / std[None, None, :]).astype(np.float32)
        x = np.zeros((N, T, D + 2), dtype=np.float32)
        x[:, 0, :D] = y_norm[:, 0, :]
        x[:, 0, D] = 1.0
        x[:, :, D + 1] = (I_arr / I_scale).astype(np.float32)
        dt = np.zeros((N, T), dtype=np.float32)
        dt[:, 1:] = np.diff(t_arr, axis=1).astype(np.float32)
        return StiffRolloutDataset(x=x, dt=dt, y=y_norm, y_raw=y_raw, t=t_arr, mean=mean, std=std)

    return {
        "train": _wrap_forced(y_train, t_train, I_train),
        "val": _wrap_forced(y_val, t_val, I_val),
        "test": _wrap_forced(y_test, t_test, I_test),
        "test_dt2x": _wrap_forced(y_dt2x, t_dt2x, I_dt2x),
    }


def load_hh_benchmark() -> Dict[str, StiffRolloutDataset]:
    if os.path.isfile(HH_CACHE_PATH):
        return load_split_dict_npz(HH_CACHE_PATH)
    splits = generate_hh_splits()
    save_split_dict_npz(HH_CACHE_PATH, splits)
    return splits
