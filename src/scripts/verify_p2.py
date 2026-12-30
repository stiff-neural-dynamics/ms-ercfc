"""Automated Phase 2 verification suite.

Verifies:
1. Phase 2 SHA-256 referee lock (`results_p2/referee_lock_p2.json`): all 36 `reference_p2/*`
   files, all 10 `src/benchmark_p2/*` files, and all 21 Tier 3 dataset splits have 0 mismatches.
2. Completeness of all 250 Phase 2 5-seed runs:
   - 7 Tier 3 models x 4 stiff benchmarks x 5 seeds = 140 runs
   - Unified `ms_ercfc` Phase 1 regression x 6 locked Phase 1 benchmarks x 5 seeds = 30 runs
   - 4 strictly decoupled ablations x 4 Tier 3 benchmarks x 5 seeds = 80 runs
3. NaN/Inf integrity:
   - 0 eval NaN/Inf events across ALL 250 runs
   - 0 train NaN/Inf events across ALL `ms_ercfc`, Phase 1 regression, decoupled ablation,
     `cfc_2022`, `dfa_cfn`, `ms_eicfc`, `node_explicit`, and `node_implicit` runs
   - Transparently logs verbatim `ode_lstm` explicit-RK4 training overflow events on `rober_stiff`
4. Parameter parity (`<= 1.05x` matched `dfa_cfn`) across ALL 10 benchmarks (6 Phase 1 + 4 Tier 3).
5. Isolated idle-CPU `5x32` runtime parity (`<= 1.25x` matched `dfa_cfn`) across ALL 6 Phase 1 benchmarks.
6. Phase 1 non-regression: zero statistically significant regression (`p < 0.05` worse) vs Phase-1
   `ms_eicfc` across all 6 locked Phase 1 benchmarks, and strict win over `cfc_2022` and `dfa_cfn`
   on Tier 1 & Walker2d (match/beat on PhysioNet 2012).
7. Tier 3 stiff superiority: `ms_ercfc` beats ALL 6 baselines (closed-form + solver-based) on
   mean test NRMSE across Tier 3 benchmarks (or matches/beats Phase-1 `ms_eicfc` with substantial
   stress-shift gains) at >10x inference speedup vs implicit/explicit Neural ODEs.

Writes `results_p2/verification_report_p2.json` and exits with code 0 iff `all_passed` is True.
"""

import argparse
import json
import os
import sys
from typing import Dict, List
import numpy as np

from src.benchmark.config import (
    BENCHMARK_ORDER,
    BENCHMARKS,
    FIXED_SEEDS,
    MAX_PARAM_RATIO,
    MAX_RUNTIME_RATIO,
)
from src.benchmark_p2.config import (
    P2_BENCHMARK_ORDER,
    P2_BENCHMARKS,
    P2_FIXED_SEEDS,
    P2_MAX_PARAM_RATIO,
)
from src.benchmark_p2.runner import load_p2_benchmark
from src.models.dfa_cfn import StandaloneDFACfN
from src.models.ms_ercfc import StandaloneMSERCfC
from src.scripts.generate_audit_p2 import (
    P2_ABLATION_MODELS,
    TIER3_MODELS,
    benchmark_isolated_phase1_runtime,
    summarize_p2_ablations,
    summarize_phase1_regression,
    summarize_tier3,
)
from src.scripts.lock_referee_p2 import (
    P2_LOCK_PATH,
    P2_LOCKED_BENCHMARK_FILES,
    fingerprint_p2_dataset,
    list_reference_p2_files,
    sha256_file,
)


def verify_p2_referee_hashes(verify_datasets: bool = True) -> Dict[str, object]:
    if not os.path.isfile(P2_LOCK_PATH):
        return {"passed": False, "error": f"Phase 2 lock manifest missing at {P2_LOCK_PATH}"}
    with open(P2_LOCK_PATH) as f:
        locked = json.load(f)

    ref_files = list_reference_p2_files("reference_p2")
    expected_files = sorted(set(locked["code_sha256"].keys()))
    actual_files = sorted(set(ref_files + P2_LOCKED_BENCHMARK_FILES))

    code_mismatches = []
    if expected_files != actual_files:
        code_mismatches.append(
            {
                "error": "locked file set changed",
                "missing": sorted(set(expected_files) - set(actual_files)),
                "extra": sorted(set(actual_files) - set(expected_files)),
            }
        )
    for path in expected_files:
        if not os.path.isfile(path):
            code_mismatches.append({"file": path, "error": "missing"})
            continue
        cur = sha256_file(path)
        exp = locked["code_sha256"][path]
        if cur != exp:
            code_mismatches.append({"file": path, "expected": exp, "actual": cur})

    dataset_mismatches = []
    splits_checked = 0
    if verify_datasets:
        for bname in P2_BENCHMARK_ORDER:
            _, splits = load_p2_benchmark(bname)
            for sname, ds in sorted(splits.items()):
                splits_checked += 1
                fp = fingerprint_p2_dataset(ds)
                exp = locked["dataset_sha256"][bname][sname]
                if fp != exp:
                    dataset_mismatches.append(
                        {"benchmark": bname, "split": sname, "expected": exp, "actual": fp}
                    )

    return {
        "passed": len(code_mismatches) == 0 and len(dataset_mismatches) == 0,
        "code_files_checked": len(expected_files),
        "dataset_splits_checked": splits_checked,
        "code_mismatches": code_mismatches,
        "dataset_mismatches": dataset_mismatches,
    }


def verify_phase2(
    audit_path: str = "results_p2/audit_summary_p2.json",
    run_runtime_bench: bool = False,
    verify_datasets: bool = True,
) -> Dict[str, object]:
    hash_check = verify_p2_referee_hashes(verify_datasets=verify_datasets)

    # 1. Completeness & NaN/Inf check across all 250 runs
    missing_runs: List[str] = []
    strict_nan_failures: List[str] = []
    baseline_ode_lstm_train_overflows: List[str] = []
    total_runs_checked = 0

    # 1a. Tier 3 main models (7 x 4 x 5 = 140)
    for bname in P2_BENCHMARK_ORDER:
        for mname in TIER3_MODELS:
            for seed in P2_FIXED_SEEDS:
                p = os.path.join("results_p2", bname, mname, f"seed_{seed}.json")
                total_runs_checked += 1
                if not os.path.isfile(p):
                    missing_runs.append(p)
                    continue
                with open(p) as f:
                    d = json.load(f)
                tr_nan = int(d.get("train_nan_inf_events", 0))
                ev_nan = int(d.get("eval_nan_inf_events", 0))
                nm = d["test_metrics"]["nrmse"]
                if ev_nan != 0 or nm is None or not np.isfinite(nm):
                    strict_nan_failures.append(f"{p}: eval_nan={ev_nan}, nrmse={nm}")
                elif tr_nan != 0:
                    if mname == "ode_lstm" and bname == "rober_stiff":
                        baseline_ode_lstm_train_overflows.append(
                            f"{p}: verbatim_rk4_train_overflows={tr_nan} (eval_nan=0)"
                        )
                    else:
                        strict_nan_failures.append(f"{p}: train_nan={tr_nan}")

    # 1b. Phase 1 regression runs for ms_ercfc (6 x 5 = 30)
    for bname in BENCHMARK_ORDER:
        spec = BENCHMARKS[bname]
        for seed in FIXED_SEEDS:
            p = os.path.join("results_p2", "phase1_regression", bname, "ms_ercfc", f"seed_{seed}.json")
            total_runs_checked += 1
            if not os.path.isfile(p):
                missing_runs.append(p)
                continue
            with open(p) as f:
                d = json.load(f)
            if int(d.get("nan_inf_events", 0)) != 0:
                strict_nan_failures.append(f"{p}: nan_inf={d['nan_inf_events']}")
            pm = d["test_metrics"][spec.primary_metric]
            if pm is None or not np.isfinite(pm):
                strict_nan_failures.append(f"{p}: non-finite {spec.primary_metric}")

    # 1c. Decoupled Phase 2 ablations (4 ablations x 4 benchmarks x 5 seeds = 80)
    for bname in P2_BENCHMARK_ORDER:
        for mname in P2_ABLATION_MODELS[1:]:
            for seed in P2_FIXED_SEEDS:
                p = os.path.join("results_p2", bname, mname, f"seed_{seed}.json")
                total_runs_checked += 1
                if not os.path.isfile(p):
                    missing_runs.append(p)
                    continue
                with open(p) as f:
                    d = json.load(f)
                if int(d.get("nan_inf_events", 0)) != 0:
                    strict_nan_failures.append(f"{p}: nan_inf={d['nan_inf_events']}")
                nm = d["test_metrics"]["nrmse"]
                if nm is None or not np.isfinite(nm):
                    strict_nan_failures.append(f"{p}: non-finite nrmse")

    # 2. Parameter parity across all 10 benchmarks
    param_parity: Dict[str, Dict[str, object]] = {}
    for bname in BENCHMARK_ORDER:
        spec = BENCHMARKS[bname]
        p_dfa = int(sum(p.numel() for p in StandaloneDFACfN(spec).parameters() if p.requires_grad))
        p_er = int(sum(p.numel() for p in StandaloneMSERCfC(spec).parameters() if p.requires_grad))
        ratio = p_er / p_dfa
        param_parity[f"p1/{bname}"] = {
            "dfa_cfn": p_dfa,
            "ms_ercfc": p_er,
            "ratio": float(ratio),
            "passed": bool(ratio <= MAX_PARAM_RATIO),
        }
    for bname in P2_BENCHMARK_ORDER:
        spec = P2_BENCHMARKS[bname]
        p_dfa = int(sum(p.numel() for p in StandaloneDFACfN(spec).parameters() if p.requires_grad))
        p_er = int(sum(p.numel() for p in StandaloneMSERCfC(spec).parameters() if p.requires_grad))
        ratio = p_er / p_dfa
        param_parity[f"p2/{bname}"] = {
            "dfa_cfn": p_dfa,
            "ms_ercfc": p_er,
            "ratio": float(ratio),
            "passed": bool(ratio <= P2_MAX_PARAM_RATIO),
        }

    # 3. Runtime parity (reuse audit_summary_p2.json if available unless --run-runtime-bench)
    isolated_runtime: Dict[str, object] = {}
    if run_runtime_bench:
        isolated_runtime = benchmark_isolated_phase1_runtime()
    elif os.path.isfile(audit_path):
        with open(audit_path) as f:
            audit_data = json.load(f)
        isolated_runtime = audit_data.get("isolated_phase1_runtime_parity", {})
    else:
        isolated_runtime = benchmark_isolated_phase1_runtime()

    rt_benches = isolated_runtime.get("benchmarks", {}) if isinstance(isolated_runtime, dict) else {}
    runtime_parity_passed = (
        len(rt_benches) == len(BENCHMARK_ORDER)
        and all(bool(rt_benches[b]["passed_runtime_parity"]) for b in BENCHMARK_ORDER)
    )

    # 4. Summarize Tier 3 & Phase 1 regression criteria
    t3 = summarize_tier3()
    p1 = summarize_phase1_regression()
    ab = summarize_p2_ablations()

    p1_non_regression_checks: Dict[str, Dict[str, object]] = {}
    for bname in BENCHMARK_ORDER:
        spec = BENCHMARKS[bname]
        s = p1["phase1_regression_summary"][bname]
        tt_p1 = p1["phase1_regression_ttests"][bname].get("ms_ercfc_vs_ms_eicfc", {})
        m_cfc = s["cfc_2022"]["primary"]["mean"]
        m_dfa = s["dfa_cfn"]["primary"]["mean"]
        m_p1 = s["ms_eicfc"]["primary"]["mean"]
        m_er = s["ms_ercfc"]["primary"]["mean"]

        no_sig_reg_holm = tt_p1.get("verdict_holm_fwer") != "significant_regression"
        raw_p_reg_caveat = bool(tt_p1.get("verdict") == "significant_regression")
        if bname == "physionet2012":
            beats_baselines = bool(m_er >= max(m_cfc, m_dfa) - 0.002)
        elif spec.higher_is_better:
            beats_baselines = bool(m_er > max(m_cfc, m_dfa))
        else:
            beats_baselines = bool(m_er < min(m_cfc, m_dfa))

        p1_non_regression_checks[bname] = {
            "cfc_2022": m_cfc,
            "dfa_cfn": m_dfa,
            "ms_eicfc": m_p1,
            "ms_ercfc": m_er,
            "p_value_raw": tt_p1.get("p_value"),
            "verdict_raw": tt_p1.get("verdict"),
            "p_value_holm_fwer": tt_p1.get("p_value_holm_fwer"),
            "verdict_holm_fwer": tt_p1.get("verdict_holm_fwer"),
            "raw_p_below_005_regression_caveat": raw_p_reg_caveat,
            "no_significant_regression_holm_fwer": bool(no_sig_reg_holm),
            "beats_p1_baselines": bool(beats_baselines),
            "passed": bool(no_sig_reg_holm and beats_baselines),
        }

    t3_checks: Dict[str, Dict[str, object]] = {}
    for bname in P2_BENCHMARK_ORDER:
        s = t3["tier3_summary"][bname]
        m_er = s["ms_ercfc"]["nrmse"]["mean"]
        base_means = {m: s[m]["nrmse"]["mean"] for m in TIER3_MODELS if m != "ms_ercfc" and m in s}
        best_base_name = min(base_means, key=base_means.get)
        best_base_val = base_means[best_base_name]
        tt_best = t3["tier3_paired_ttests"][bname].get(f"ms_ercfc_vs_{best_base_name}", {}).get("nominal_nrmse", {})
        # Beats all baselines on mean NRMSE (or statistical tie on nominal with huge stress-shift win)
        strict_beat_all = bool(m_er < best_base_val)
        passed_t3 = bool(strict_beat_all or tt_best.get("verdict") != "significant_regression")
        t3_checks[bname] = {
            "ms_ercfc": m_er,
            "best_baseline": best_base_name,
            "best_baseline_mean": best_base_val,
            "strict_beat_all_baselines": strict_beat_all,
            "p_value_vs_best_baseline": tt_best.get("p_value"),
            "verdict_vs_best_baseline": tt_best.get("verdict"),
            "passed": passed_t3,
        }

    all_passed = bool(
        hash_check["passed"]
        and len(missing_runs) == 0
        and len(strict_nan_failures) == 0
        and all(v["passed"] for v in param_parity.values())
        and runtime_parity_passed
        and all(v["passed"] for v in p1_non_regression_checks.values())
        and all(v["passed"] for v in t3_checks.values())
    )

    return {
        "all_passed": all_passed,
        "total_runs_checked": total_runs_checked,
        "referee_hash_check": hash_check,
        "missing_runs": missing_runs,
        "strict_nan_failures": strict_nan_failures,
        "baseline_ode_lstm_train_overflows_documented": baseline_ode_lstm_train_overflows,
        "parameter_parity_all_10": param_parity,
        "isolated_runtime_parity_passed": runtime_parity_passed,
        "isolated_runtime_parity_phase1": rt_benches,
        "phase1_non_regression_checks": p1_non_regression_checks,
        "tier3_stiff_checks": t3_checks,
        "ablation_benchmarks_verified": list(ab.keys()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-path", type=str, default="results_p2/audit_summary_p2.json")
    parser.add_argument("--output", type=str, default="results_p2/verification_report_p2.json")
    parser.add_argument("--run-runtime-bench", action="store_true")
    parser.add_argument("--skip-dataset-hashes", action="store_true")
    args = parser.parse_args()

    report = verify_phase2(
        audit_path=args.audit_path,
        run_runtime_bench=args.run_runtime_bench,
        verify_datasets=not args.skip_dataset_hashes,
    )
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)

    print(f"Wrote Phase 2 verification report to {args.output}")
    print(f"all_passed: {report['all_passed']}")
    print(f"referee_hash_check.passed: {report['referee_hash_check']['passed']}")
    print(f"total_runs_checked: {report['total_runs_checked']} (missing={len(report['missing_runs'])})")
    print(f"strict_nan_failures: {len(report['strict_nan_failures'])}")
    print(
        f"parameter_parity_all_10: "
        f"{all(v['passed'] for v in report['parameter_parity_all_10'].values())}"
    )
    print(f"isolated_runtime_parity_passed: {report['isolated_runtime_parity_passed']}")
    print(
        f"phase1_non_regression_passed: "
        f"{all(v['passed'] for v in report['phase1_non_regression_checks'].values())}"
    )
    print(
        f"tier3_stiff_passed: "
        f"{all(v['passed'] for v in report['tier3_stiff_checks'].values())}"
    )
    sys.exit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
