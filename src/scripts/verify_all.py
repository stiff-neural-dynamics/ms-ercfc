"""Automated verification suite for referee integrity, parity limits, zero NaNs,
5-seed completeness, and benchmark success criteria.

Exits with code 0 iff EVERY check passes; writes results/verification_report.json.
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch

from src.benchmark.config import (
    BENCHMARK_ORDER,
    BENCHMARKS,
    FIXED_SEEDS,
    MAX_PARAM_RATIO,
    MAX_RUNTIME_RATIO,
)
from src.benchmark.runner import _compute_loss, _make_loader, load_benchmark_datasets
from src.models import get_model_factory
from src.scripts.lock_referee import (
    LOCK_PATH,
    LOCKED_CODE_FILES,
    fingerprint_dataset,
    sha256_file,
)


def verify_referee_hashes(verify_datasets: bool = True) -> Dict[str, object]:
    if not os.path.isfile(LOCK_PATH):
        return {"passed": False, "error": f"Lock manifest missing at {LOCK_PATH}"}
    with open(LOCK_PATH) as f:
        locked = json.load(f)

    code_mismatches = []
    for path in LOCKED_CODE_FILES:
        cur = sha256_file(path)
        exp = locked["code_sha256"].get(path)
        if cur != exp:
            code_mismatches.append({"file": path, "expected": exp, "actual": cur})

    dataset_mismatches = []
    if verify_datasets:
        for bname in BENCHMARK_ORDER:
            _, datasets, _ = load_benchmark_datasets(bname)
            for split, ds in datasets.items():
                fp = fingerprint_dataset(ds)
                exp = locked["dataset_sha256"][bname][split]
                if fp != exp:
                    dataset_mismatches.append(
                        {"benchmark": bname, "split": split, "expected": exp, "actual": fp}
                    )

    return {
        "passed": len(code_mismatches) == 0 and len(dataset_mismatches) == 0,
        "code_files_checked": len(LOCKED_CODE_FILES),
        "code_mismatches": code_mismatches,
        "dataset_mismatches": dataset_mismatches,
    }


def benchmark_isolated_runtime_parity(
    proposed_model: str = "ms_eicfc",
    baseline_model: str = "dfa_cfn",
    n_steps: int = 32,
    n_repeats: int = 5,
    n_threads: int = 4,
) -> Dict[str, Dict[str, float]]:
    """Measure clean interleaved back-to-back wall-clock training epoch time on identical hardware."""
    torch.set_num_threads(n_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    timings: Dict[str, Dict[str, float]] = {}

    for bname in BENCHMARK_ORDER:
        spec, datasets, collate_fn = load_benchmark_datasets(bname)
        loader = _make_loader(datasets["train"], spec.batch_size, False, collate_fn, 42)
        batches = []
        for idx, batch in enumerate(loader):
            batches.append(batch)
            if idx + 1 >= n_steps + 2:
                break
        n_total_batches = len(loader)
        measured_batches = batches[2 : 2 + n_steps]

        models_and_opts = {}
        for tag, mname in [("dfa", baseline_model), ("proposed", proposed_model)]:
            torch.manual_seed(42)
            model = get_model_factory(mname)(spec).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=spec.default_lr)
            model.train()
            # Warmup 2 steps
            for wb in batches[:2]:
                opt.zero_grad(set_to_none=True)
                out = model(
                    wb["x"].to(device),
                    wb["dt"].to(device),
                    obs_mask=wb["obs_mask"].to(device) if "obs_mask" in wb else None,
                    step_mask=wb["step_mask"].to(device) if "step_mask" in wb else None,
                )
                loss = _compute_loss(spec, out, wb["y"].to(device))
                loss.backward()
                opt.step()
            models_and_opts[tag] = (model, opt)

        samples = {"dfa": [], "proposed": []}
        for rep in range(n_repeats):
            order = ("dfa", "proposed") if (rep % 2 == 0) else ("proposed", "dfa")
            for tag in order:
                model, opt = models_and_opts[tag]
                t0 = time.perf_counter()
                for mb in measured_batches:
                    opt.zero_grad(set_to_none=True)
                    out = model(
                        mb["x"].to(device),
                        mb["dt"].to(device),
                        obs_mask=mb["obs_mask"].to(device) if "obs_mask" in mb else None,
                        step_mask=mb["step_mask"].to(device) if "step_mask" in mb else None,
                    )
                    loss = _compute_loss(spec, out, mb["y"].to(device))
                    loss.backward()
                    opt.step()
                elapsed = time.perf_counter() - t0
                sec_per_step = elapsed / max(len(measured_batches), 1)
                samples[tag].append(float(sec_per_step * n_total_batches))

        dfa_med = float(np.median(samples["dfa"]))
        prop_med = float(np.median(samples["proposed"]))
        ratio = prop_med / max(dfa_med, 1e-9)
        timings[bname] = {
            "dfa_epoch_sec": dfa_med,
            "proposed_epoch_sec": prop_med,
            "runtime_ratio": float(ratio),
            "passed": bool(ratio <= MAX_RUNTIME_RATIO),
        }
    return timings


def verify_results(
    proposed_model: str = "ms_eicfc",
    results_dir: str = "results",
    run_runtime_bench: bool = True,
    verify_datasets: bool = True,
) -> Dict[str, object]:
    models = ["cfc_2022", "dfa_cfn", proposed_model]
    hash_check = verify_referee_hashes(verify_datasets=verify_datasets)

    missing_runs: List[str] = []
    nan_failures: List[str] = []
    param_parity: Dict[str, Dict[str, object]] = {}
    logged_runtime_parity: Dict[str, Dict[str, object]] = {}
    summary: Dict[str, Dict[str, Dict[str, object]]] = {}
    criteria_checks: Dict[str, Dict[str, object]] = {}

    for bname in BENCHMARK_ORDER:
        spec = BENCHMARKS[bname]
        summary[bname] = {}
        for mname in models:
            prim_vals, aux_vals, ep_secs, param_counts = [], [], [], []
            for seed in FIXED_SEEDS:
                p = os.path.join(results_dir, bname, mname, f"seed_{seed}.json")
                if not os.path.isfile(p):
                    missing_runs.append(p)
                    continue
                with open(p) as f:
                    d = json.load(f)
                if int(d.get("nan_inf_events", 0)) != 0:
                    nan_failures.append(f"{bname}/{mname}/seed_{seed}: nan_inf={d['nan_inf_events']}")
                pm = d["test_metrics"][spec.primary_metric]
                if pm is None or not np.isfinite(pm):
                    nan_failures.append(f"{bname}/{mname}/seed_{seed}: non-finite primary metric")
                else:
                    prim_vals.append(float(pm))
                if spec.task_type == "seq_regression":
                    aux_vals.append(float(d["test_metrics"]["nrmse"]))
                else:
                    aux_vals.append(float(d["test_metrics"]["roc_auc"]))
                ep_secs.append(float(d["mean_epoch_sec"]))
                param_counts.append(int(d["param_count"]))

            summary[bname][mname] = {
                "n_seeds": len(prim_vals),
                "primary_metric": spec.primary_metric,
                "mean": float(np.mean(prim_vals)) if prim_vals else None,
                "std": float(np.std(prim_vals)) if prim_vals else None,
                "aux_mean": float(np.mean(aux_vals)) if aux_vals else None,
                "aux_std": float(np.std(aux_vals)) if aux_vals else None,
                "param_count": param_counts[0] if param_counts else None,
                "logged_epoch_sec": float(np.mean(ep_secs)) if ep_secs else None,
            }

        # Parameter parity & logged runtime parity
        p_dfa = summary[bname]["dfa_cfn"]["param_count"]
        p_prop = summary[bname][proposed_model]["param_count"]
        if p_dfa and p_prop:
            pr = p_prop / p_dfa
            param_parity[bname] = {
                "dfa_cfn": p_dfa,
                "proposed": p_prop,
                "ratio": float(pr),
                "passed": bool(pr <= MAX_PARAM_RATIO),
            }

        t_dfa = summary[bname]["dfa_cfn"]["logged_epoch_sec"]
        t_prop = summary[bname][proposed_model]["logged_epoch_sec"]
        if t_dfa and t_prop:
            tr = t_prop / t_dfa
            logged_runtime_parity[bname] = {
                "dfa_epoch_sec": t_dfa,
                "proposed_epoch_sec": t_prop,
                "ratio": float(tr),
                "passed": bool(tr <= MAX_RUNTIME_RATIO),
            }

        # Benchmark success criteria
        m_cfc = summary[bname]["cfc_2022"]["mean"]
        m_dfa = summary[bname]["dfa_cfn"]["mean"]
        m_prop = summary[bname][proposed_model]["mean"]
        if m_cfc is not None and m_dfa is not None and m_prop is not None:
            if bname == "physionet2012":
                # Match or beat both on PhysioNet 2012 (within 0.002 tolerance for "match", or strictly beat)
                best_base = max(m_cfc, m_dfa)
                passed_crit = bool(m_prop >= best_base - 0.002)
                strict_beat = bool(m_prop > best_base)
            elif spec.higher_is_better:
                best_base = max(m_cfc, m_dfa)
                passed_crit = bool(m_prop > best_base)
                strict_beat = passed_crit
            else:
                best_base = min(m_cfc, m_dfa)
                passed_crit = bool(m_prop < best_base)
                strict_beat = passed_crit
            criteria_checks[bname] = {
                "cfc_2022": m_cfc,
                "dfa_cfn": m_dfa,
                "proposed": m_prop,
                "strict_beat_both": strict_beat,
                "passed": passed_crit,
            }

    isolated_runtime = (
        benchmark_isolated_runtime_parity(proposed_model=proposed_model)
        if run_runtime_bench
        else {}
    )

    all_passed = (
        hash_check["passed"]
        and len(missing_runs) == 0
        and len(nan_failures) == 0
        and all(v["passed"] for v in param_parity.values())
        and (
            all(v["passed"] for v in isolated_runtime.values())
            if run_runtime_bench
            else all(v["passed"] for v in logged_runtime_parity.values())
        )
        and len(criteria_checks) == len(BENCHMARK_ORDER)
        and all(v["passed"] for v in criteria_checks.values())
    )

    report = {
        "all_passed": all_passed,
        "proposed_model": proposed_model,
        "referee_hash_check": hash_check,
        "missing_runs": missing_runs,
        "nan_inf_failures": nan_failures,
        "parameter_parity": param_parity,
        "logged_runtime_parity": logged_runtime_parity,
        "isolated_runtime_parity": isolated_runtime,
        "benchmark_success_criteria": criteria_checks,
        "summary": summary,
    }
    out_path = os.path.join(results_dir, "verification_report.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proposed", type=str, default="ms_eicfc")
    parser.add_argument("--skip-runtime-bench", action="store_true")
    parser.add_argument("--skip-dataset-hashes", action="store_true")
    args = parser.parse_args()

    report = verify_results(
        proposed_model=args.proposed,
        run_runtime_bench=not args.skip_runtime_bench,
        verify_datasets=not args.skip_dataset_hashes,
    )
    print(json.dumps(
        {
            "all_passed": report["all_passed"],
            "referee_hash_passed": report["referee_hash_check"]["passed"],
            "missing_runs_count": len(report["missing_runs"]),
            "nan_inf_failures_count": len(report["nan_inf_failures"]),
            "parameter_parity": {k: f"{v['ratio']:.4f}x ({'OK' if v['passed'] else 'FAIL'})" for k, v in report["parameter_parity"].items()},
            "isolated_runtime_parity": {k: f"{v['runtime_ratio']:.4f}x ({'OK' if v['passed'] else 'FAIL'})" for k, v in report["isolated_runtime_parity"].items()},
            "criteria": report["benchmark_success_criteria"],
        },
        indent=2,
    ))
    sys.exit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
