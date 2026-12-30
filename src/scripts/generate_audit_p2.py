"""Generate comprehensive audit-grade Phase 2 statistical & mechanistic summary.

Computes (strictly on idle CPU when --run-runtime-bench is set):
1. Complete 5-seed mean +/- std tables across all 7 Tier 3 models on all 4 stiff benchmarks
   (nominal NRMSE, worst-species, trace y2, mass conservation, jump-timing MAE, spike F1,
   stress splits, fast/slow breakdown, and solver NFE stats).
2. Exact paired 5-seed t-tests (scipy.stats.ttest_rel) comparing `ms_ercfc` against EVERY
   Tier 3 baseline (explicitly distinguishing statistically significant wins p < 0.05 from ties).
3. Complete 5-seed Phase 1 non-regression comparison of `ms_ercfc` vs locked Phase 1 `ms_eicfc`,
   `cfc_2022`, and `dfa_cfn` with exact paired 5-seed t-tests across all 6 Phase 1 benchmarks.
4. Complete 5-seed decoupled Phase 2 ablation summary (4 strictly orthogonal flags x 4 Tier 3 tasks).
5. Isolated idle-CPU `5x32` interleaved training runtime parity (`ms_ercfc` vs `dfa_cfn` and
   `ms_eicfc`) across all 6 Phase 1 tasks + isolated inference latency (ms/trajectory) & speedup
   factors across all 7 Tier 3 models on all 4 stiff tasks.
6. Apples-to-apples gate dead-zone rates (g*(1-g) < 0.01) and exact forward-mode AD log-dt
   sensitivity bucketed by dt decade.

Writes `results_p2/audit_summary_p2.json`.
"""

import argparse
import json
import os
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy import stats
import torch

from src.benchmark.config import (
    BENCHMARK_ORDER,
    BENCHMARKS,
    FIXED_SEEDS,
    MAX_PARAM_RATIO,
    MAX_RUNTIME_RATIO,
)
from src.benchmark.runner import _compute_loss, _make_loader, load_benchmark_datasets
from src.benchmark_p2.config import (
    P2_BENCHMARK_ORDER,
    P2_BENCHMARKS,
    P2_DT_DECADE_EDGES,
    P2_FIXED_SEEDS,
    P2_MAX_PARAM_RATIO,
)
from src.benchmark_p2.diagnostics import measure_inference_latency_ms_per_traj
from src.benchmark_p2.runner import load_p2_benchmark
from src.models.p2_registry import get_p2_model_factory


TIER3_MODELS: List[str] = [
    "cfc_2022",
    "dfa_cfn",
    "ms_eicfc",
    "ode_lstm",
    "node_explicit",
    "node_implicit",
    "ms_ercfc",
]

P2_ABLATION_MODELS: List[str] = [
    "ms_ercfc",
    "ms_ercfc_no_radau",
    "ms_ercfc_no_input_gate",
    "ms_ercfc_no_qssa",
    "ms_ercfc_no_wide_spec",
]


def _paired_ttest(
    vals_a: List[float], vals_b: List[float], higher_is_better: bool = False
) -> Dict[str, object]:
    """Paired 5-seed t-test comparing model A (proposed) vs model B (baseline)."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diff = a - b
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    if len(diff) < 2 or std_diff < 1e-15:
        t_stat = 0.0 if abs(mean_diff) < 1e-15 else float(np.sign(mean_diff) * 1e6)
        p_val = 1.0 if abs(mean_diff) < 1e-15 else 0.0
    else:
        res = stats.ttest_rel(a, b)
        t_stat = float(res.statistic)
        p_val = float(res.pvalue)

    a_better = (mean_diff > 0.0) if higher_is_better else (mean_diff < 0.0)
    if p_val < 0.05:
        verdict = "significant_win" if a_better else "significant_regression"
    else:
        verdict = "statistical_tie"

    return {
        "mean_a": float(np.mean(a)),
        "std_a": float(np.std(a)),
        "mean_b": float(np.mean(b)),
        "std_b": float(np.std(b)),
        "mean_diff_a_minus_b": mean_diff,
        "rel_change_pct": float(100.0 * mean_diff / max(abs(float(np.mean(b))), 1e-12)),
        "t_stat": t_stat,
        "p_value": p_val,
        "significant_005": bool(p_val < 0.05),
        "verdict": verdict,
    }


def _agg_mean_std(vals: List[float]) -> Dict[str, Optional[float]]:
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not clean:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": float(np.mean(clean)),
        "std": float(np.std(clean)),
        "n": len(clean),
        "per_seed": clean,
    }


def _load_p2_seeds(bname: str, mname: str, results_dir: str = "results_p2") -> List[Dict]:
    out = []
    for seed in P2_FIXED_SEEDS:
        p = os.path.join(results_dir, bname, mname, f"seed_{seed}.json")
        if os.path.isfile(p):
            with open(p) as f:
                out.append(json.load(f))
    return out


def summarize_tier3(results_dir: str = "results_p2") -> Dict[str, object]:
    summary: Dict[str, Dict[str, object]] = {}
    ttests: Dict[str, Dict[str, object]] = {}
    diagnostics_agg: Dict[str, Dict[str, object]] = {}

    for bname in P2_BENCHMARK_ORDER:
        summary[bname] = {}
        ttests[bname] = {}
        diagnostics_agg[bname] = {}
        per_model_nrmse: Dict[str, List[float]] = {}
        per_model_stress: Dict[str, Dict[str, List[float]]] = {}

        for mname in TIER3_MODELS:
            recs = _load_p2_seeds(bname, mname, results_dir)
            if not recs:
                continue
            nrmses = [r["test_metrics"]["nrmse"] for r in recs]
            per_model_nrmse[mname] = nrmses

            entry: Dict[str, object] = {
                "n_seeds": len(recs),
                "param_count": int(recs[0]["param_count"]),
                "lr": float(recs[0]["lr"]),
                "train_nan_inf_total": int(sum(r.get("train_nan_inf_events", 0) for r in recs)),
                "eval_nan_inf_total": int(sum(r.get("eval_nan_inf_events", 0) for r in recs)),
                "mean_epoch_sec": _agg_mean_std([r["mean_epoch_sec"] for r in recs]),
                "nrmse": _agg_mean_std(nrmses),
                "worst_species_nrmse": _agg_mean_std(
                    [r["test_metrics"]["worst_species_nrmse"] for r in recs]
                ),
            }
            # Benchmark-specific domain metrics
            for extra_key in (
                "jump_timing_mae",
                "jump_f1",
                "y1_nrmse",
                "y2_nrmse",
                "y3_nrmse",
                "mass_err_mean",
                "mass_err_max",
                "voltage_nrmse",
                "spike_f1",
                "spike_timing_mae_ms",
                "spike_peak_mae_mv",
            ):
                if extra_key in recs[0]["test_metrics"]:
                    entry[extra_key] = _agg_mean_std(
                        [r["test_metrics"].get(extra_key) for r in recs]
                    )

            # Stress splits
            stress_agg: Dict[str, object] = {}
            per_model_stress[mname] = {}
            for sname in sorted(recs[0].get("stress_metrics", {}).keys()):
                svals = [r["stress_metrics"][sname]["nrmse"] for r in recs if sname in r.get("stress_metrics", {})]
                per_model_stress[mname][sname] = svals
                stress_agg[sname] = _agg_mean_std(svals)
            entry["stress_nrmse"] = stress_agg

            # Logged fast/slow breakdown & solver stats
            fs_list = [r["diagnostics"]["fast_slow_breakdown"] for r in recs if r.get("diagnostics")]
            if fs_list:
                entry["fast_nrmse"] = _agg_mean_std([x["fast_nrmse"] for x in fs_list])
                entry["slow_nrmse"] = _agg_mean_std([x["slow_nrmse"] for x in fs_list])
                entry["fast_slow_ratio"] = _agg_mean_std([x["fast_slow_ratio"] for x in fs_list])
            lat_list = [r["diagnostics"]["inference_latency"] for r in recs if r.get("diagnostics")]
            if lat_list:
                entry["logged_batched_ms_per_traj"] = _agg_mean_std(
                    [x["batched_ms_per_traj"] for x in lat_list]
                )
            ss_list = [
                r["diagnostics"]["solver_stats"]
                for r in recs
                if r.get("diagnostics") and r["diagnostics"].get("solver_stats")
            ]
            if ss_list:
                entry["mean_nfe_per_traj"] = _agg_mean_std(
                    [x.get("mean_nfe_per_traj") for x in ss_list]
                )
                if "nfe_cap_hits" in ss_list[0]:
                    entry["nfe_cap_hits_total"] = int(sum(x.get("nfe_cap_hits", 0) for x in ss_list))

            summary[bname][mname] = entry

            # Decade-wise gate dead-zone & forward-AD sensitivity
            dec_gate: Dict[str, object] = {}
            dec_sens: Dict[str, object] = {}
            sens_methods = set()
            for label, _, _ in P2_DT_DECADE_EDGES:
                dz_vals, sens_vals = [], []
                for r in recs:
                    gs = r.get("diagnostics", {}).get("gate_and_sensitivity", {})
                    if "sensitivity_method" in gs:
                        sens_methods.add(gs["sensitivity_method"])
                    g_info = gs.get("gate_by_decade", {}).get(label)
                    if g_info and g_info.get("dead_zone_rate") is not None:
                        dz_vals.append(g_info["dead_zone_rate"])
                    s_info = gs.get("log_dt_sensitivity_by_decade", {}).get(label)
                    if s_info and s_info.get("log_dt_sensitivity") is not None:
                        sens_vals.append(s_info["log_dt_sensitivity"])
                if dz_vals:
                    dec_gate[label] = _agg_mean_std(dz_vals)
                if sens_vals:
                    dec_sens[label] = _agg_mean_std(sens_vals)
            diagnostics_agg[bname][mname] = {
                "sensitivity_methods": sorted(sens_methods),
                "dead_zone_by_decade": dec_gate,
                "log_dt_sensitivity_by_decade": dec_sens,
            }

        # Paired 5-seed t-tests: ms_ercfc vs every baseline
        if "ms_ercfc" in per_model_nrmse and len(per_model_nrmse["ms_ercfc"]) == len(P2_FIXED_SEEDS):
            for base in TIER3_MODELS:
                if base == "ms_ercfc" or base not in per_model_nrmse:
                    continue
                if len(per_model_nrmse[base]) != len(P2_FIXED_SEEDS):
                    continue
                tt_entry: Dict[str, object] = {
                    "nominal_nrmse": _paired_ttest(
                        per_model_nrmse["ms_ercfc"], per_model_nrmse[base], higher_is_better=False
                    )
                }
                for sname, vals_a in per_model_stress.get("ms_ercfc", {}).items():
                    vals_b = per_model_stress.get(base, {}).get(sname, [])
                    if len(vals_a) == len(P2_FIXED_SEEDS) and len(vals_b) == len(P2_FIXED_SEEDS):
                        tt_entry[sname] = _paired_ttest(vals_a, vals_b, higher_is_better=False)
                ttests[bname][f"ms_ercfc_vs_{base}"] = tt_entry

    return {
        "tier3_summary": summary,
        "tier3_paired_ttests": ttests,
        "tier3_diagnostics": diagnostics_agg,
    }


def summarize_phase1_regression(
    p1_results_dir: str = "results",
    p2_reg_dir: str = "results_p2/phase1_regression",
) -> Dict[str, object]:
    summary: Dict[str, Dict[str, object]] = {}
    ttests: Dict[str, Dict[str, object]] = {}

    for bname in BENCHMARK_ORDER:
        spec = BENCHMARKS[bname]
        pm = spec.primary_metric
        summary[bname] = {}
        ttests[bname] = {}
        per_model_vals: Dict[str, List[float]] = {}

        for mname, rdir in [
            ("cfc_2022", p1_results_dir),
            ("dfa_cfn", p1_results_dir),
            ("ms_eicfc", p1_results_dir),
            ("ms_ercfc", p2_reg_dir),
        ]:
            vals, nrmses, nans = [], [], 0
            pcount = None
            lr = None
            for seed in FIXED_SEEDS:
                p = os.path.join(rdir, bname, mname, f"seed_{seed}.json")
                if not os.path.isfile(p):
                    continue
                with open(p) as f:
                    d = json.load(f)
                vals.append(float(d["test_metrics"][pm]))
                if "nrmse" in d["test_metrics"]:
                    nrmses.append(float(d["test_metrics"]["nrmse"]))
                nans += int(d.get("nan_inf_events", 0))
                pcount = int(d["param_count"])
                lr = float(d["lr"])
            per_model_vals[mname] = vals
            summary[bname][mname] = {
                "n_seeds": len(vals),
                "primary_metric": pm,
                "higher_is_better": spec.higher_is_better,
                "param_count": pcount,
                "lr": lr,
                "nan_inf_total": nans,
                "primary": _agg_mean_std(vals),
                "nrmse": _agg_mean_std(nrmses) if nrmses else None,
            }

        if len(per_model_vals.get("ms_ercfc", [])) == len(FIXED_SEEDS):
            for base in ("cfc_2022", "dfa_cfn", "ms_eicfc"):
                if len(per_model_vals.get(base, [])) == len(FIXED_SEEDS):
                    ttests[bname][f"ms_ercfc_vs_{base}"] = _paired_ttest(
                        per_model_vals["ms_ercfc"],
                        per_model_vals[base],
                        higher_is_better=spec.higher_is_better,
                    )

    # Apply Holm-Bonferroni family-wise error rate (FWER) correction across the 6 simultaneous
    # Phase 1 benchmarks for each baseline comparison (keeping exact raw p_value untouched).
    for base in ("cfc_2022", "dfa_cfn", "ms_eicfc"):
        key = f"ms_ercfc_vs_{base}"
        present = [b for b in BENCHMARK_ORDER if key in ttests.get(b, {})]
        m = len(present)
        if m == 0:
            continue
        order = sorted(present, key=lambda b: float(ttests[b][key]["p_value"]))
        running_max = 0.0
        for rank, b in enumerate(order):
            raw_p = float(ttests[b][key]["p_value"])
            adj_p = min(1.0, max(running_max, raw_p * (m - rank)))
            running_max = adj_p
            entry = ttests[b][key]
            spec = BENCHMARKS[b]
            a_better = (
                entry["mean_diff_a_minus_b"] > 0.0
                if spec.higher_is_better
                else entry["mean_diff_a_minus_b"] < 0.0
            )
            if adj_p < 0.05:
                v_holm = "significant_win" if a_better else "significant_regression"
            else:
                v_holm = "statistical_tie"
            entry["p_value_holm_fwer"] = float(adj_p)
            entry["significant_holm_005"] = bool(adj_p < 0.05)
            entry["verdict_holm_fwer"] = v_holm

    return {
        "phase1_regression_summary": summary,
        "phase1_regression_ttests": ttests,
    }


def summarize_p2_ablations(results_dir: str = "results_p2") -> Dict[str, object]:
    out: Dict[str, Dict[str, object]] = {}
    for bname in P2_BENCHMARK_ORDER:
        out[bname] = {}
        full_recs = _load_p2_seeds(bname, "ms_ercfc", results_dir)
        full_nrmses = [r["test_metrics"]["nrmse"] for r in full_recs]
        for mname in P2_ABLATION_MODELS:
            recs = _load_p2_seeds(bname, mname, results_dir)
            if not recs:
                continue
            nrmses = [r["test_metrics"]["nrmse"] for r in recs]
            stress_agg = {}
            for sname in sorted(recs[0].get("stress_metrics", {}).keys()):
                stress_agg[sname] = _agg_mean_std(
                    [r["stress_metrics"][sname]["nrmse"] for r in recs]
                )
            entry: Dict[str, object] = {
                "n_seeds": len(recs),
                "param_count": int(recs[0]["param_count"]),
                "nan_inf_total": int(sum(r.get("nan_inf_events", 0) for r in recs)),
                "nrmse": _agg_mean_std(nrmses),
                "worst_species_nrmse": _agg_mean_std(
                    [r["test_metrics"]["worst_species_nrmse"] for r in recs]
                ),
                "stress_nrmse": stress_agg,
            }
            if mname != "ms_ercfc" and len(full_nrmses) == len(P2_FIXED_SEEDS) and len(nrmses) == len(P2_FIXED_SEEDS):
                entry["paired_ttest_full_vs_ablated"] = _paired_ttest(
                    full_nrmses, nrmses, higher_is_better=False
                )
            out[bname][mname] = entry
    return out


def benchmark_isolated_phase1_runtime(
    n_steps: int = 32,
    n_repeats: int = 5,
    n_threads: int = 4,
) -> Dict[str, object]:
    """Exact Phase-1 protocol (5x32 interleaved batches) for ms_ercfc vs dfa_cfn & ms_eicfc."""
    torch.set_num_threads(n_threads)
    device = torch.device("cpu")
    out: Dict[str, Dict[str, object]] = {}

    for bname in BENCHMARK_ORDER:
        spec, datasets, collate_fn = load_benchmark_datasets(bname)
        loader = _make_loader(datasets["train"], spec.batch_size, False, collate_fn, 42)
        batches = []
        for idx, batch in enumerate(loader):
            batches.append(batch)
            if idx + 1 >= n_steps + 2:
                break
        n_total_batches = len(loader)
        measured = batches[2 : 2 + n_steps]

        models_and_opts = {}
        param_counts = {}
        for mname in ("dfa_cfn", "ms_eicfc", "ms_ercfc"):
            torch.manual_seed(42)
            model = get_p2_model_factory(mname)(spec).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=spec.default_lr)
            model.train()
            param_counts[mname] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
            for wb in batches[:2]:
                opt.zero_grad(set_to_none=True)
                o = model(
                    wb["x"],
                    wb["dt"],
                    obs_mask=wb.get("obs_mask"),
                    step_mask=wb.get("step_mask"),
                )
                _compute_loss(spec, o, wb["y"]).backward()
                opt.step()
            models_and_opts[mname] = (model, opt)

        samples: Dict[str, List[float]] = {m: [] for m in ("dfa_cfn", "ms_eicfc", "ms_ercfc")}
        order_fwd = ("dfa_cfn", "ms_eicfc", "ms_ercfc")
        order_rev = ("ms_ercfc", "ms_eicfc", "dfa_cfn")
        for rep in range(n_repeats):
            for mname in (order_fwd if rep % 2 == 0 else order_rev):
                model, opt = models_and_opts[mname]
                t0 = time.perf_counter()
                for mb in measured:
                    opt.zero_grad(set_to_none=True)
                    o = model(
                        mb["x"],
                        mb["dt"],
                        obs_mask=mb.get("obs_mask"),
                        step_mask=mb.get("step_mask"),
                    )
                    _compute_loss(spec, o, mb["y"]).backward()
                    opt.step()
                elapsed = time.perf_counter() - t0
                samples[mname].append(float((elapsed / max(len(measured), 1)) * n_total_batches))

        dfa_med = float(np.median(samples["dfa_cfn"]))
        p1_med = float(np.median(samples["ms_eicfc"]))
        p2_med = float(np.median(samples["ms_ercfc"]))
        ratio_dfa = p2_med / max(dfa_med, 1e-9)
        ratio_p1 = p2_med / max(p1_med, 1e-9)
        out[bname] = {
            "dfa_cfn_epoch_sec": dfa_med,
            "ms_eicfc_epoch_sec": p1_med,
            "ms_ercfc_epoch_sec": p2_med,
            "ms_ercfc_over_dfa_ratio": float(ratio_dfa),
            "ms_ercfc_over_ms_eicfc_ratio": float(ratio_p1),
            "param_ratio_over_dfa": float(param_counts["ms_ercfc"] / param_counts["dfa_cfn"]),
            "passed_runtime_parity": bool(ratio_dfa <= MAX_RUNTIME_RATIO),
            "passed_param_parity": bool(
                param_counts["ms_ercfc"] / param_counts["dfa_cfn"] <= MAX_PARAM_RATIO
            ),
            "samples_sec": samples,
        }
        print(
            f"[P1-TIME] {bname:22s} | dfa={dfa_med:.2f}s | p1={p1_med:.2f}s | "
            f"ms_ercfc={p2_med:.2f}s ({ratio_dfa:.3f}x dfa, {ratio_p1:.3f}x p1) | "
            f"pass={ratio_dfa <= MAX_RUNTIME_RATIO}",
            flush=True,
        )
    return {
        "n_steps": n_steps,
        "n_repeats": n_repeats,
        "n_threads": n_threads,
        "benchmarks": out,
    }


def benchmark_isolated_tier3_latency(
    ckpt_dir: str = "data/checkpoints_p2",
    n_threads: int = 4,
    n_repeats: int = 5,
) -> Dict[str, Dict[str, object]]:
    """Measure clean idle-CPU inference latency (ms/trajectory) across all 7 Tier 3 models."""
    torch.set_num_threads(n_threads)
    device = torch.device("cpu")
    out: Dict[str, Dict[str, object]] = {}

    for bname in P2_BENCHMARK_ORDER:
        spec, splits = load_p2_benchmark(bname)
        test_ds = splits["test"]
        out[bname] = {}
        for mname in TIER3_MODELS:
            torch.manual_seed(42)
            model = get_p2_model_factory(mname)(spec).to(device)
            ckpt_path = os.path.join(ckpt_dir, bname, mname, "seed_42.pt")
            if os.path.isfile(ckpt_path):
                state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                if isinstance(state, dict) and "state_dict" in state:
                    model.load_state_dict(state["state_dict"])
                elif isinstance(state, dict) and "model_state_dict" in state:
                    model.load_state_dict(state["model_state_dict"])
                else:
                    model.load_state_dict(state)
            model.eval()
            lat = measure_inference_latency_ms_per_traj(
                model,
                test_ds,
                device,
                batch_size=spec.batch_size,
                n_repeats=n_repeats if mname not in ("node_explicit", "node_implicit") else 2,
            )
            out[bname][mname] = {
                "batched_ms_per_traj": float(lat["batched_ms_per_traj"]),
                "single_ms_per_traj": float(lat["single_ms_per_traj"]),
                "param_count": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            }

        er_ms = out[bname]["ms_ercfc"]["batched_ms_per_traj"]
        for mname in TIER3_MODELS:
            out[bname][mname]["speedup_ms_ercfc_over_model"] = float(
                out[bname][mname]["batched_ms_per_traj"] / max(er_ms, 1e-9)
            )
        print(
            f"[T3-LAT]  {bname:16s} | ms_ercfc={er_ms:.3f}ms | "
            f"ode_lstm={out[bname]['ode_lstm']['batched_ms_per_traj']:.2f}ms "
            f"({out[bname]['ode_lstm']['speedup_ms_ercfc_over_model']:.1f}x) | "
            f"node_imp={out[bname]['node_implicit']['batched_ms_per_traj']:.2f}ms "
            f"({out[bname]['node_implicit']['speedup_ms_ercfc_over_model']:.1f}x) | "
            f"node_exp={out[bname]['node_explicit']['batched_ms_per_traj']:.2f}ms "
            f"({out[bname]['node_explicit']['speedup_ms_ercfc_over_model']:.1f}x)",
            flush=True,
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default="results_p2/audit_summary_p2.json")
    parser.add_argument("--skip-runtime-bench", action="store_true")
    parser.add_argument("--reuse-runtime-bench", action="store_true")
    parser.add_argument("--n-threads", type=int, default=4)
    args = parser.parse_args()

    existing_rt = {}
    if args.reuse_runtime_bench and os.path.isfile(args.output):
        with open(args.output) as f:
            prev = json.load(f)
        for k in ("isolated_phase1_runtime_parity", "isolated_tier3_inference_latency"):
            if k in prev:
                existing_rt[k] = prev[k]

    t3 = summarize_tier3()
    p1 = summarize_phase1_regression()
    ab = summarize_p2_ablations()

    payload: Dict[str, object] = {
        **t3,
        **p1,
        "tier3_ablations": ab,
    }
    if args.reuse_runtime_bench and existing_rt:
        payload.update(existing_rt)
    elif not args.skip_runtime_bench:
        payload["isolated_phase1_runtime_parity"] = benchmark_isolated_phase1_runtime(
            n_threads=args.n_threads
        )
        payload["isolated_tier3_inference_latency"] = benchmark_isolated_tier3_latency(
            n_threads=args.n_threads
        )

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote audit summary to {args.output}")


if __name__ == "__main__":
    main()
