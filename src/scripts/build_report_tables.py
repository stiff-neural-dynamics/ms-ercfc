"""Programmatically extract all exact 5-seed benchmark, zero-shot shift, mechanistic
diagnostic, parity, and ablation tables from logged JSON outputs under results/.
"""

import json
import os
from typing import Dict, List

import numpy as np

from src.benchmark.config import BENCHMARK_ORDER, BENCHMARKS, FIXED_SEEDS

RESULTS_DIR = "results"
DECADES = ["1e-3", "1e-2", "1e-1", "1e0", "1e1", "1e2"]
MAIN_MODELS = ["cfc_2022", "dfa_cfn", "ms_eicfc"]
ABLATION_MODELS = [
    "ms_eicfc",
    "ms_eicfc_no_foh",
    "ms_eicfc_no_rot",
    "ms_eicfc_no_haar",
    "ms_eicfc_no_laplace",
    "ms_eicfc_no_impulse",
]


def load_runs(bname: str, mname: str, seeds=FIXED_SEEDS) -> List[Dict]:
    runs = []
    for s in seeds:
        p = os.path.join(RESULTS_DIR, bname, mname, f"seed_{s}.json")
        if os.path.isfile(p):
            with open(p) as f:
                runs.append(json.load(f))
    return runs


def fmt(vals: List[float], digits: int = 4) -> str:
    if not vals:
        return "N/A"
    return f"{np.mean(vals):.{digits}f} ± {np.std(vals):.{digits}f}"


def main() -> None:
    print("### TABLE 1: Main 5-Seed Benchmark Results")
    for bname in BENCHMARK_ORDER:
        spec = BENCHMARKS[bname]
        pm = spec.primary_metric
        row = [bname, pm]
        for m in MAIN_MODELS:
            runs = load_runs(bname, m)
            vals = [r["test_metrics"][pm] for r in runs]
            digs = 5 if bname == "oscillator_multiscale" else 4
            extra = ""
            if bname == "oscillator_multiscale" and runs:
                nrmses = [r["test_metrics"]["nrmse"] for r in runs]
                extra = f" (NRMSE {fmt(nrmses, 4)})"
            row.append(f"{fmt(vals, digs)}{extra}")
        print(" | ".join(row))

    print("\n### TABLE 2: Zero-Shot 5x Finer & 5x Coarser dt-Scale Shift")
    for bname in BENCHMARK_ORDER:
        spec = BENCHMARKS[bname]
        pm = spec.primary_metric
        digs = 5 if bname == "oscillator_multiscale" else 4
        print(f"Benchmark: {bname} ({pm})")
        for m in MAIN_MODELS:
            runs = load_runs(bname, m)
            if not runs:
                continue
            nom = [r["test_metrics"][pm] for r in runs]
            fin = [r["zero_shot_dt_shift"]["5x_finer"][pm] for r in runs]
            coa = [r["zero_shot_dt_shift"]["5x_coarser"][pm] for r in runs]
            print(f"  {m:10s}: 5x_finer={fmt(fin, digs)} | nom={fmt(nom, digs)} | 5x_coarser={fmt(coa, digs)}")

    print("\n### TABLE 3: Oscillator Per-Decade Test MSE & NRMSE")
    for m in MAIN_MODELS:
        runs = load_runs("oscillator_multiscale", m)
        if not runs:
            continue
        cells = []
        for dec in DECADES:
            vs = [r["test_metrics"]["by_decade"][dec]["mse"] for r in runs]
            cells.append(f"{dec}:{np.mean(vs):.5f}")
        print(f"  {m:10s}: " + " | ".join(cells))

    print("\n### TABLE 4: Gate Saturation, Dead-Zone, and Log-dt Sensitivity (Oscillator Probe)")
    for metric_key in ["gate_saturation_rate", "dead_zone_rate", "log_dt_sensitivity"]:
        print(f"Metric: {metric_key}")
        for m in MAIN_MODELS:
            runs = load_runs("oscillator_multiscale", m)
            if not runs:
                continue
            cells = []
            for dec in DECADES:
                vs = [r["diagnostics"]["saturation_probe_by_decade"][dec][metric_key] for r in runs]
                cells.append(f"{dec}:{np.mean(vs):.4f}")
            print(f"  {m:10s}: " + " | ".join(cells))

    print("\n### TABLE 5: Controlled Gradient Flow Across Micro (1e-3) vs Gap (1e2)")
    for bname in ["xor_multiscale", "oscillator_multiscale", "walker2d_bursty"]:
        print(f"Benchmark: {bname}")
        for m in MAIN_MODELS:
            runs = load_runs(bname, m)
            if not runs:
                continue
            parts = []
            for reg in ["micro_1e-3", "medium_1e0", "gap_1e2"]:
                hnorm = [r["diagnostics"]["gradient_flow"]["controlled_probe"][reg]["hidden_grad_mean"] for r in runs]
                tpnorm = [r["diagnostics"]["gradient_flow"]["controlled_probe"][reg]["time_param_grad_norm"] for r in runs]
                ret = [r["diagnostics"]["gradient_flow"]["controlled_probe"][reg]["early_to_late_grad_ratio"] for r in runs]
                parts.append(f"{reg}(h={np.mean(hnorm):.4g}, tp={np.mean(tpnorm):.4g}, ret={np.mean(ret):.4f})")
            print(f"  {m:10s}: " + " | ".join(parts))

    print("\n### TABLE 6: Component Ablations (5-Seed)")
    for bname in ["xor_multiscale", "oscillator_multiscale", "walker2d_bursty"]:
        spec = BENCHMARKS[bname]
        pm = spec.primary_metric
        digs = 5 if bname == "oscillator_multiscale" else 4
        print(f"Benchmark: {bname} ({pm})")
        for m in ABLATION_MODELS:
            runs = load_runs(bname, m)
            if not runs:
                continue
            nom = [r["test_metrics"][pm] for r in runs]
            fin = [r["zero_shot_dt_shift"]["5x_finer"][pm] for r in runs]
            coa = [r["zero_shot_dt_shift"]["5x_coarser"][pm] for r in runs]
            print(f"  {m:22s} (n={len(runs)}): test={fmt(nom, digs)} | 5x_f={fmt(fin, digs)} | 5x_c={fmt(coa, digs)}")


if __name__ == "__main__":
    main()
