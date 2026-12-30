"""Reproducible read-only audit script writing `results/audit_summary.json`.

Computes (without modifying any locked referee files or retraining the 165 runs):
1. Exact forward-mode autograd log-dt sensitivity ||dh_k / d(ln dt)|| / ||h_k||
   and absolute ||dh_k / d(ln dt)||_2 across all 6 decades on saved
   `oscillator_multiscale` 5-seed checkpoints for CfC-2022, DFA-CfN, and MS-EICfC.
2. Apples-to-apples gate dead-zone rate `g*(1 - g) < 0.01` (using `c0` alone for
   MS-EICfC alongside logged `gate_deriv < 0.01`, `|dc0/d ln dt| < 0.01`, and
   `a*exp(-a) < 0.01`).
3. Trained MS-EICfC `log_rate_anchor`, `gamma`, `a = gamma * 100`, and `w0(1e2)`
   percentiles pooled across all 5 seeds (160 modes).
4. Paired 5-seed two-sided and one-sided t-tests (`ms_eicfc` vs `cfc_2022` and
   `ms_eicfc` vs `dfa_cfn`) across all 6 benchmarks.
5. Isolated idle-core epoch runtime across all 3 models (`cfc_2022`, `dfa_cfn`,
   `ms_eicfc`) via cyclic interleaved 3x16 batch timing.
6. Decoupled `xor_multiscale` 5-seed scratch ablation outputs (`no_phase_impulse`
   and `zero_h0_xavier_phase`) parsed from `data/logs/item3_xor.log`.
7. Exact float32/float64 evaluation of DFA-CfN `w(dt) = exp((1 + 2 ln dt) / dt)`.
"""

import json
import math
import os
import re
import time
from typing import Dict, List

import numpy as np
from scipy import stats
import torch

from src.benchmark.config import BENCHMARK_ORDER, BENCHMARKS, FIXED_SEEDS, PROBE_DT_DECADES
from src.benchmark.runner import _compute_loss, _make_loader, load_benchmark_datasets
from src.models import get_model_factory


DECADES = ["1e-3", "1e-2", "1e-1", "1e0", "1e1", "1e2"]


def compute_oscillator_checkpoint_audit() -> Dict[str, object]:
    spec, datasets, col = load_benchmark_datasets("oscillator_multiscale")
    loader = _make_loader(datasets["test"], spec.batch_size, False, col, 42)
    batch = next(iter(loader))
    x = batch["x"][:64]  # exact match to diagnostics.py probe_batch["x"][:64]
    B, T, _ = x.shape

    models = ["cfc_2022", "dfa_cfn", "ms_eicfc"]
    decades = list(PROBE_DT_DECADES)

    ag_rel: Dict[str, Dict[str, List[float]]] = {m: {d: [] for d in DECADES} for m in models}
    ag_abs: Dict[str, Dict[str, List[float]]] = {m: {d: [] for d in DECADES} for m in models}
    dz_logged: Dict[str, Dict[str, List[float]]] = {m: {d: [] for d in DECADES} for m in models}
    dz_c0_bern: Dict[str, List[float]] = {d: [] for d in DECADES}
    dz_c0_cont: Dict[str, List[float]] = {d: [] for d in DECADES}
    dz_w0_cont: Dict[str, List[float]] = {d: [] for d in DECADES}

    rho_all, gamma_all, a100_all, w0_100_all = [], [], [], []

    for mname in models:
        for seed in FIXED_SEEDS:
            ckpt_path = f"data/checkpoints/oscillator_multiscale/{mname}/seed_{seed}.pt"
            model = get_model_factory(mname)(spec)
            state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            model.eval()

            if mname == "ms_eicfc":
                rho = model.rnn_cell.log_rate_anchor.detach().view(-1).numpy()
                gamma = np.exp(np.clip(rho, -9.0, 7.0))
                a_100 = gamma * 100.0
                w0_100 = np.where(a_100 < 30.0, np.exp(-np.clip(a_100, 0.0, 30.0)), 0.0)
                rho_all.append(rho)
                gamma_all.append(gamma)
                a100_all.append(a_100)
                w0_100_all.append(w0_100)

            for dt_label, dt_val in zip(DECADES, decades):
                dt_const = torch.full((B, T), float(dt_val), dtype=torch.float32)
                with torch.no_grad():
                    _, diag = model.forward_with_diagnostics(x, dt_const, retain_hidden_grads=False)
                    g_logged = diag["gate_deriv"].detach().numpy()
                    dz_logged[mname][dt_label].append(float(np.mean(g_logged < 0.01)))

                    if mname == "ms_eicfc":
                        c0 = diag["gates"].detach().numpy()
                        rho_t = model.rnn_cell.log_rate_anchor.detach().view(1, 1, -1)
                        gamma_t = torch.exp(torch.clamp(rho_t, -9.0, 7.0))
                        a_m = (torch.full((B, T, 1), float(dt_val)) * gamma_t).repeat_interleave(2, dim=-1).numpy()
                        dz_c0_bern[dt_label].append(float(np.mean((c0 * (1.0 - c0)) < 0.01)))
                        dz_c0_cont[dt_label].append(float(np.mean((a_m * c0) < 0.01)))
                        w0_m = np.where(a_m < 30.0, np.exp(-np.clip(a_m, 0.0, 30.0)), 0.0)
                        dz_w0_cont[dt_label].append(float(np.mean((a_m * w0_m) < 0.01)))

                # Exact forward-mode dual-tensor AD: d(h_k)/d(ln dt) under dt = dt_val * exp(s)
                with torch.autograd.forward_ad.dual_level():
                    s_zero = torch.tensor(0.0, dtype=torch.float32)
                    s_dual = torch.autograd.forward_ad.make_dual(s_zero, torch.ones_like(s_zero))
                    dt_dual = dt_const * torch.exp(s_dual)
                    _, diag_dual = model.forward_with_diagnostics(x, dt_dual, retain_hidden_grads=False)
                    h_dual = torch.stack(diag_dual["hiddens"], dim=1)
                    h_primal, dh_dlogdt = torch.autograd.forward_ad.unpack_dual(h_dual)
                    if dh_dlogdt is None:
                        dh_dlogdt = torch.zeros_like(h_primal)
                    abs_norm = torch.linalg.norm(dh_dlogdt, dim=-1).detach().numpy()
                    h_norm = torch.linalg.norm(h_primal, dim=-1).detach().numpy()
                    ag_rel[mname][dt_label].append(float(np.mean(abs_norm / np.maximum(h_norm, 1e-8))))
                    ag_abs[mname][dt_label].append(float(np.mean(abs_norm)))

    def _agg(d: Dict[str, List[float]]) -> Dict[str, Dict[str, float]]:
        return {
            dec: {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "per_seed": [float(v) for v in vals],
            }
            for dec, vals in d.items()
        }

    rho_cat = np.concatenate(rho_all)
    gamma_cat = np.concatenate(gamma_all)
    a100_cat = np.concatenate(a100_all)
    w0_100_cat = np.concatenate(w0_100_all)
    pcts = [0, 10, 25, 50, 75, 90, 100]

    return {
        "benchmark": "oscillator_multiscale",
        "probe_samples": 64,
        "seeds": list(FIXED_SEEDS),
        "forward_ad_log_dt_sensitivity_relative": {m: _agg(ag_rel[m]) for m in models},
        "forward_ad_log_dt_sensitivity_absolute": {m: _agg(ag_abs[m]) for m in models},
        "dead_zone_logged_gate_deriv_lt_0.01": {m: _agg(dz_logged[m]) for m in models},
        "dead_zone_apples_to_apples_g_times_1_minus_g_lt_0.01": {
            "cfc_2022": _agg(dz_logged["cfc_2022"]),
            "dfa_cfn": _agg(dz_logged["dfa_cfn"]),
            "ms_eicfc": _agg(dz_c0_bern),
        },
        "ms_eicfc_c0_additional_dead_zones": {
            "abs_dc0_d_ln_dt_lt_0.01": _agg(dz_c0_cont),
            "a_exp_neg_a_lt_0.01": _agg(dz_w0_cont),
        },
        "ms_eicfc_trained_log_rate_anchor_at_dt_1e2": {
            "n_modes_pooled": int(len(rho_cat)),
            "percentiles": pcts,
            "log_rate_anchor": [float(v) for v in np.percentile(rho_cat, pcts)],
            "gamma": [float(v) for v in np.percentile(gamma_cat, pcts)],
            "a_at_1e2": [float(v) for v in np.percentile(a100_cat, pcts)],
            "w0_at_1e2": [float(v) for v in np.percentile(w0_100_cat, pcts)],
            "frac_w0_lt_0.01": float(np.mean(w0_100_cat < 0.01)),
            "frac_w0_in_0.01_to_0.99": float(np.mean((w0_100_cat >= 0.01) & (w0_100_cat <= 0.99))),
            "frac_w0_gt_0.99": float(np.mean(w0_100_cat > 0.99)),
        },
    }


def compute_paired_ttests() -> Dict[str, object]:
    out: Dict[str, object] = {}
    for bname in BENCHMARK_ORDER:
        spec = BENCHMARKS[bname]
        pm = spec.primary_metric
        vals = {}
        for m in ["cfc_2022", "dfa_cfn", "ms_eicfc"]:
            arr = []
            for s in FIXED_SEEDS:
                with open(f"results/{bname}/{m}/seed_{s}.json") as f:
                    arr.append(float(json.load(f)["test_metrics"][pm]))
            vals[m] = np.array(arr, dtype=np.float64)

        b_entry: Dict[str, object] = {
            "primary_metric": pm,
            "higher_is_better": bool(spec.higher_is_better),
            "seeds": list(FIXED_SEEDS),
            "comparisons": {},
        }
        for base in ["cfc_2022", "dfa_cfn"]:
            diff = vals["ms_eicfc"] - vals[base]
            improv = diff if spec.higher_is_better else -diff
            t_stat, p_two = stats.ttest_rel(vals["ms_eicfc"], vals[base])
            t_dir = float(t_stat if spec.higher_is_better else -t_stat)
            p_one = float(stats.t.sf(t_dir, df=len(FIXED_SEEDS) - 1))
            b_entry["comparisons"][f"ms_eicfc_vs_{base}"] = {
                "mean_diff": float(np.mean(diff)),
                "sd_diff_ddof1": float(np.std(diff, ddof=1)),
                "t_stat": float(t_stat),
                "df": int(len(FIXED_SEEDS) - 1),
                "p_two_sided": float(p_two),
                "p_one_sided_ms_better": float(p_one),
                "per_seed_improvement": [float(v) for v in improv],
                "significant_two_sided_alpha_0.05": bool(p_two < 0.05),
            }
        out[bname] = b_entry
    return out


def compute_three_model_isolated_runtime(n_steps: int = 16, n_threads: int = 4) -> Dict[str, object]:
    torch.set_num_threads(n_threads)
    device = torch.device("cpu")
    timings: Dict[str, object] = {}

    for bname in BENCHMARK_ORDER:
        spec, datasets, col = load_benchmark_datasets(bname)
        loader = _make_loader(datasets["train"], spec.batch_size, False, col, 42)
        batches = [b for _, b in zip(range(n_steps + 2), loader)]
        n_total = len(loader)
        measured = batches[2 : 2 + n_steps]

        m_opts = {}
        for mname in ["cfc_2022", "dfa_cfn", "ms_eicfc"]:
            torch.manual_seed(42)
            model = get_model_factory(mname)(spec).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=spec.default_lr)
            model.train()
            for wb in batches[:2]:
                opt.zero_grad(set_to_none=True)
                out = model(
                    wb["x"], wb["dt"],
                    obs_mask=wb.get("obs_mask"), step_mask=wb.get("step_mask"),
                )
                _compute_loss(spec, out, wb["y"]).backward()
                opt.step()
            m_opts[mname] = (model, opt)

        samples = {"cfc_2022": [], "dfa_cfn": [], "ms_eicfc": []}
        orders = [
            ("cfc_2022", "dfa_cfn", "ms_eicfc"),
            ("dfa_cfn", "ms_eicfc", "cfc_2022"),
            ("ms_eicfc", "cfc_2022", "dfa_cfn"),
        ]
        for order in orders:
            for mname in order:
                model, opt = m_opts[mname]
                t0 = time.perf_counter()
                for mb in measured:
                    opt.zero_grad(set_to_none=True)
                    out = model(
                        mb["x"], mb["dt"],
                        obs_mask=mb.get("obs_mask"), step_mask=mb.get("step_mask"),
                    )
                    _compute_loss(spec, out, mb["y"]).backward()
                    opt.step()
                sec = (time.perf_counter() - t0) / len(measured) * n_total
                samples[mname].append(float(sec))

        t_cfc = float(np.median(samples["cfc_2022"]))
        t_dfa = float(np.median(samples["dfa_cfn"]))
        t_ms = float(np.median(samples["ms_eicfc"]))
        timings[bname] = {
            "cfc_2022_epoch_sec": t_cfc,
            "dfa_cfn_epoch_sec": t_dfa,
            "ms_eicfc_epoch_sec": t_ms,
            "ms_over_dfa_ratio": float(t_ms / max(t_dfa, 1e-9)),
            "ms_over_cfc_ratio": float(t_ms / max(t_cfc, 1e-9)),
            "cfc_over_dfa_ratio": float(t_cfc / max(t_dfa, 1e-9)),
            "samples_sec": samples,
        }
    return {
        "n_steps": n_steps,
        "n_repeats": 3,
        "n_threads": n_threads,
        "benchmarks": timings,
    }


def parse_item3_decoupled_xor(log_path: str = "data/logs/item3_xor.log") -> Dict[str, object]:
    pattern = re.compile(
        r"\[(?P<variant>\S+)\s*\]\s+seed=\s*(?P<seed>\d+)\s+\|\s+val=(?P<val>[\d.]+)\s+\|"
        r"\s+test=(?P<test>[\d.]+)\s+\|\s+5x_f=(?P<finer>[\d.]+)\s+\|\s+5x_c=(?P<coarser>[\d.]+)\s+\|\s+nan=(?P<nan>\d+)"
    )
    by_var: Dict[str, List[Dict[str, object]]] = {}
    with open(log_path) as f:
        for line in f:
            m = pattern.search(line)
            if m:
                v = m.group("variant")
                by_var.setdefault(v, []).append(
                    {
                        "seed": int(m.group("seed")),
                        "val_accuracy": float(m.group("val")),
                        "test_accuracy": float(m.group("test")),
                        "shift_5x_finer_accuracy": float(m.group("finer")),
                        "shift_5x_coarser_accuracy": float(m.group("coarser")),
                        "nan_inf_events": int(m.group("nan")),
                    }
                )
    out: Dict[str, object] = {"benchmark": "xor_multiscale", "lr": 1e-3, "epochs": 50, "variants": {}}
    for v, rows in by_var.items():
        rows_sorted = sorted(rows, key=lambda r: r["seed"])
        te = [r["test_accuracy"] for r in rows_sorted]
        fi = [r["shift_5x_finer_accuracy"] for r in rows_sorted]
        co = [r["shift_5x_coarser_accuracy"] for r in rows_sorted]
        out["variants"][v] = {
            "n_seeds": len(rows_sorted),
            "test_mean": float(np.mean(te)),
            "test_std": float(np.std(te)),
            "shift_5x_finer_mean": float(np.mean(fi)),
            "shift_5x_finer_std": float(np.std(fi)),
            "shift_5x_coarser_mean": float(np.mean(co)),
            "shift_5x_coarser_std": float(np.std(co)),
            "total_nan_inf": int(sum(r["nan_inf_events"] for r in rows_sorted)),
            "per_seed": rows_sorted,
        }
    return out


def compute_dfa_w_precision_table() -> List[Dict[str, float]]:
    rows = []
    for dt in [0.04, 0.045, 0.048, 0.05, 0.08, 0.1, 0.51, 0.75, 1.0, math.e ** 0.5, 10.0]:
        t32 = torch.tensor(dt, dtype=torch.float32)
        inv32 = 1.0 / t32
        w32 = float(torch.exp(inv32 * (1.0 - 2.0 * torch.log(inv32))).item())
        arg64 = float((1.0 + 2.0 * math.log(dt)) / dt)
        w64 = float(math.exp(arg64)) if arg64 > -700 else 0.0
        rows.append({"dt": float(dt), "exponent": arg64, "w_fp64": w64, "w_fp32": w32})
    return rows


def main() -> None:
    print("Computing oscillator checkpoint audit (forward-AD, c0*(1-c0) dead-zone, log_rate_anchor)...", flush=True)
    osc_audit = compute_oscillator_checkpoint_audit()
    print("Computing paired 5-seed t-tests across all 6 benchmarks...", flush=True)
    ttests = compute_paired_ttests()
    print("Measuring isolated 3-model idle-core epoch runtime...", flush=True)
    rt3 = compute_three_model_isolated_runtime()
    print("Parsing decoupled xor_multiscale 5-seed ablation log...", flush=True)
    item3 = parse_item3_decoupled_xor()
    dfa_w = compute_dfa_w_precision_table()

    summary = {
        "oscillator_checkpoint_audit": osc_audit,
        "paired_5seed_ttests": ttests,
        "isolated_3model_runtime": rt3,
        "decoupled_xor_multiscale_ablations": item3,
        "dfa_w_dt_exact_precision": dfa_w,
    }
    os.makedirs("results", exist_ok=True)
    out_path = "results/audit_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {out_path} cleanly.", flush=True)
    for b, v in rt3["benchmarks"].items():
        print(
            f"  [RT3] {b:22s}: cfc={v['cfc_2022_epoch_sec']:.2f}s | dfa={v['dfa_cfn_epoch_sec']:.2f}s | "
            f"ms={v['ms_eicfc_epoch_sec']:.2f}s | ms/dfa={v['ms_over_dfa_ratio']:.4f}x | ms/cfc={v['ms_over_cfc_ratio']:.4f}x",
            flush=True,
        )


if __name__ == "__main__":
    main()
