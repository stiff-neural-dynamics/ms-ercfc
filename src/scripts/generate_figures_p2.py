"""Generate all 5 publication-quality Phase 2 figures directly from logged JSONs and checkpoints.

Outputs under `figures_p2/`:
1. fig1_tier3_comparison.png        — 4-benchmark Tier 3 stiff comparison (nominal + stress splits)
2. fig2_pareto_speedup.png          — Accuracy (NRMSE) vs Inference Latency (ms/traj) Pareto frontier
3. fig3_stiff_rollouts.png          — Open-loop stiff rollouts (VDP jumps, ROBER y2~1e-5, HH spikes)
4. fig4_unified_p1_p2_parity.png    — Unified Problem 1 non-regression & 10-task param/runtime parity
5. fig5_p2_ablations_diagnostics.png — Decoupled 5-seed Phase 2 ablations + decade diagnostics
"""

import json
import os
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.benchmark.config import BENCHMARK_ORDER, BENCHMARKS
from src.benchmark_p2.config import P2_BENCHMARK_ORDER, P2_BENCHMARKS, P2_DT_DECADE_EDGES
from src.benchmark_p2.runner import load_p2_benchmark
from src.models.p2_registry import get_p2_model_factory


OUT_DIR = "figures_p2"
AUDIT_PATH = "results_p2/audit_summary_p2.json"

MODEL_STYLE = {
    "cfc_2022": {"label": "CfC (2022)", "color": "#8c8c8c", "marker": "s"},
    "dfa_cfn": {"label": "DFA-CfN (2026)", "color": "#d62728", "marker": "D"},
    "ms_eicfc": {"label": "MS-EICfC (Phase 1)", "color": "#ff7f0e", "marker": "^"},
    "ode_lstm": {"label": "ODE-LSTM (RK4)", "color": "#9467bd", "marker": "v"},
    "node_explicit": {"label": "Neural ODE (Explicit)", "color": "#8c564b", "marker": "P"},
    "node_implicit": {"label": "Neural ODE (SDIRK2)", "color": "#1f77b4", "marker": "X"},
    "ms_ercfc": {"label": "MS-ER-CfC (Unified)", "color": "#008060", "marker": "*"},
}

BENCH_TITLES = {
    "vdp_stiff": r"Stiff Van der Pol ($\kappa_J \approx 10^5$)",
    "rober_stiff": r"Robertson Kinetics ($\kappa_J \approx 5\times 10^8$)",
    "pollu_stiff": r"20-Species Pollution ($\kappa_J \approx 10^6$)",
    "hh_stiff_forced": r"Forced Hodgkin–Huxley ($\kappa_J \approx 10^4$)",
}

P1_SHORT = {
    "xor_standard": "XOR Std\n(Acc↑)",
    "xor_multiscale": "XOR MS\n(Acc↑)",
    "oscillator_multiscale": "Osc MS\n(MSE↓)",
    "walker2d_standard": "Walk Std\n(MSE↓)",
    "walker2d_bursty": "Walk Burst\n(MSE↓)",
    "physionet2012": "PhysioNet\n(AUC↑)",
}


def _setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "figure.dpi": 200,
        }
    )


def fig1_tier3_comparison(audit: Dict) -> None:
    """2x2 panel: Nominal + zero-shot stress-shift NRMSE across all 7 models on Tier 3."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))
    models = list(MODEL_STYLE.keys())
    stress_pick = {
        "vdp_stiff": ("test_mu1000", r"$\mu=1000$"),
        "rober_stiff": ("test_dt2x", r"$2\times\Delta t$"),
        "pollu_stiff": ("test_dt2x", r"$2\times\Delta t$"),
        "hh_stiff_forced": ("test_dt2x", r"$2\times\Delta t$"),
    }

    for ax, bname in zip(axes.flat, P2_BENCHMARK_ORDER):
        s_b = audit["tier3_summary"][bname]
        skey, slabel = stress_pick[bname]
        x = np.arange(len(models))
        w = 0.37

        nom_m, nom_s, str_m, str_s = [], [], [], []
        for m in models:
            nom_m.append(s_b[m]["nrmse"]["mean"])
            nom_s.append(s_b[m]["nrmse"]["std"])
            str_m.append(s_b[m]["stress_nrmse"][skey]["mean"])
            str_s.append(s_b[m]["stress_nrmse"][skey]["std"])

        colors = [MODEL_STYLE[m]["color"] for m in models]
        bars1 = ax.bar(
            x - w / 2, nom_m, w, yerr=nom_s, capsize=2.5,
            color=colors, alpha=0.92, edgecolor="black", linewidth=0.6, label="Nominal Test"
        )
        bars2 = ax.bar(
            x + w / 2, str_m, w, yerr=str_s, capsize=2.5,
            color=colors, alpha=0.45, edgecolor="black", linewidth=0.6, hatch="//",
            label=f"Zero-Shot ({slabel})"
        )

        # Log y-scale on rober_stiff because ode_lstm explodes to ~1600!
        if bname == "rober_stiff":
            ax.set_yscale("log")
            ax.set_ylim(0.004, 8000)
            ymax = 8000.0
        else:
            top_val = max(
                max(m + s for m, s in zip(nom_m, nom_s)),
                max(m + s for m, s in zip(str_m, str_s)),
            )
            ymax = top_val * 1.22
            ax.set_ylim(0.0, ymax)

        for bar, val, std in zip(bars1, nom_m, nom_s):
            fmt = f"{val:.4f}" if val < 0.05 else (f"{val:.3f}" if val < 10 else f"{val:.0f}")
            ypos = (val + std) * 1.38 if bname == "rober_stiff" else (val + std) + ymax * 0.018
            ax.text(
                bar.get_x() + bar.get_width() / 2, ypos, fmt,
                ha="center", va="bottom", fontsize=7.3, fontweight="bold" if bar is bars1[-1] else "normal",
                color="#005540" if bar is bars1[-1] else "#222222", rotation=0,
            )

        ax.set_title(BENCH_TITLES[bname])
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_STYLE[m]["label"].replace(" ", "\n", 1) for m in models], fontsize=7.8)
        ax.set_ylabel("Open-Loop Rollout NRMSE (lower is better)")
        ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        "Tier 3 Intrinsic ODE Stiffness Benchmarks (5-Seed Mean ± Std, Open-Loop Rollout)",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(OUT_DIR, "fig1_tier3_comparison.png"), dpi=220)
    plt.close(fig)


def fig2_pareto_speedup(audit: Dict) -> None:
    """2x2 Pareto frontier: Accuracy (NRMSE) vs Isolated Inference Latency (ms/traj, log-x)."""
    from matplotlib.ticker import NullFormatter

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.8))
    models = list(MODEL_STYLE.keys())
    lat_data = audit["isolated_tier3_inference_latency"]

    box_pos = {
        "vdp_stiff": (0.97, 0.95, "top", "right"),
        "rober_stiff": (0.03, 0.72, "top", "left"),
        "pollu_stiff": (0.97, 0.06, "bottom", "right"),
        "hh_stiff_forced": (0.03, 0.95, "top", "left"),
    }

    for ax, bname in zip(axes.flat, P2_BENCHMARK_ORDER):
        s_b = audit["tier3_summary"][bname]
        l_b = lat_data[bname]

        y_vals = []
        for m in models:
            st = MODEL_STYLE[m]
            x_ms = l_b[m]["batched_ms_per_traj"]
            y_err = s_b[m]["nrmse"]["mean"]
            y_std = s_b[m]["nrmse"]["std"]
            y_vals.append(y_err)
            ax.errorbar(
                x_ms, y_err, yerr=y_std, fmt=st["marker"], color=st["color"],
                markersize=10.5 if m == "ms_ercfc" else 7.5,
                markeredgecolor="black", markeredgewidth=0.7,
                capsize=3, linewidth=1.2, label=st["label"], zorder=10 if m == "ms_ercfc" else 5,
            )
            if m in ("ms_ercfc", "ms_eicfc", "node_explicit", "node_implicit", "ode_lstm"):
                short = {
                    "ms_ercfc": "MS-ER-CfC",
                    "ms_eicfc": "MS-EICfC",
                    "node_explicit": "NODE-Exp",
                    "node_implicit": "NODE-SDIRK2",
                    "ode_lstm": "ODE-LSTM",
                }[m]
                dx, dy = (8, -4) if m == "ms_ercfc" else (6, 4)
                if m == "node_explicit":
                    dx, dy = (-54, 6)
                elif m == "node_implicit" and bname == "pollu_stiff":
                    dx, dy = (-68, -12)
                ax.annotate(
                    short, (x_ms, y_err), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.8, fontweight="bold" if m == "ms_ercfc" else "normal",
                    color=st["color"],
                )

        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        if bname in ("rober_stiff", "pollu_stiff"):
            ax.set_yscale("log")
            ax.set_ylim(min(y_vals) * 0.55, max(y_vals) * 2.4)
        else:
            ymin = min(y_vals)
            ymax = max(y_vals)
            ax.set_ylim(max(0.0, ymin - 0.14 * (ymax - ymin)), ymax + 0.16 * (ymax - ymin))
        ax.set_title(BENCH_TITLES[bname])
        ax.set_xlabel("Isolated Inference Latency (ms / trajectory, log scale)")
        ax.set_ylabel("Open-Loop Test NRMSE (lower is better)")

        sp_imp = l_b["node_implicit"]["speedup_ms_ercfc_over_model"]
        sp_exp = l_b["node_explicit"]["speedup_ms_ercfc_over_model"]
        bx, by, bva, bha = box_pos[bname]
        ax.text(
            bx, by,
            f"MS-ER-CfC speedup:\n{sp_imp:.1f}× vs SDIRK2  |  {sp_exp:.1f}× vs Dopri5",
            transform=ax.transAxes, va=bva, ha=bha, fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#eefaf5", edgecolor="#008060", alpha=0.92),
        )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=4, fontsize=8.5,
        bbox_to_anchor=(0.5, 0.01), frameon=True,
    )
    fig.suptitle(
        "Stiff Dynamics Pareto Frontier: Open-Loop Accuracy vs. Wall-Clock Inference Speed",
        fontsize=12.5, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.955])
    fig.savefig(os.path.join(OUT_DIR, "fig2_pareto_speedup.png"), dpi=220)
    plt.close(fig)


@torch.no_grad()
def _predict_seed42(bname: str, mname: str, sample_idx: int = 0):
    ckpt = os.path.join("data", "checkpoints_p2", bname, mname, "seed_42.pt")
    export_path = os.path.join("results_p2", f"rollouts_seed42_{mname}.json")
    if not os.path.isfile(ckpt) and os.path.isfile(export_path):
        with open(export_path) as f:
            rec = json.load(f)["rollouts"].get(bname)
        if rec is not None and int(rec["sample_idx"]) == int(sample_idx):
            return (
                np.asarray(rec["t"], dtype=np.float64),
                np.asarray(rec["y_true"], dtype=np.float64),
                np.asarray(rec["y_pred"], dtype=np.float64),
            )
    spec, splits = load_p2_benchmark(bname)
    ds = splits["test"]
    model = get_p2_model_factory(mname)(spec)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        model.load_state_dict(state["state_dict"])
    elif isinstance(state, dict) and "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)
    model.eval()
    x = ds.x[sample_idx : sample_idx + 1]
    dt = ds.dt[sample_idx : sample_idx + 1]
    pred_norm = model(x, dt).cpu().numpy()[0]
    pred_phys = ds.denormalize(pred_norm[None, ...])[0]
    true_phys = ds.y_raw[sample_idx]
    t = ds.t[sample_idx]
    return t, true_phys, pred_phys


def fig3_stiff_rollouts() -> None:
    """3-row open-loop stiff rollout gallery: VDP jumps, ROBER trace y2~1e-5, HH spike train."""
    fig, axes = plt.subplots(3, 1, figsize=(12.2, 9.8))
    compare_models = ["dfa_cfn", "node_implicit", "ms_eicfc", "ms_ercfc"]

    # Panel A: Van der Pol relaxation oscillator fast coordinate x(t)
    ax = axes[0]
    t, y_true, _ = _predict_seed42("vdp_stiff", "ms_ercfc", sample_idx=3)
    ax.plot(t, y_true[:, 0], color="black", linewidth=2.2, label="Radau Ground Truth", zorder=10)
    for m in compare_models:
        _, _, yp = _predict_seed42("vdp_stiff", m, sample_idx=3)
        st = MODEL_STYLE[m]
        lw = 2.0 if m == "ms_ercfc" else 1.25
        ls = "-" if m == "ms_ercfc" else "--"
        ax.plot(t, yp[:, 0], color=st["color"], linewidth=lw, linestyle=ls, alpha=0.92, label=st["label"])
    ax.set_title(r"(a) Stiff Van der Pol Open-Loop Rollout ($\mu=100$, Fast Variable $x(t)$ with $O(1/\mu)$ Relaxation Jumps)")
    ax.set_xlabel("Slow Time $t$")
    ax.set_ylabel(r"$x(t)$")
    ax.set_ylim(-2.5, 2.95)
    ax.legend(loc="upper right", ncol=5, fontsize=8.0)

    # Panel B: Robertson kinetics trace species y2(t) ~ 1e-5 on log-time axis [1e-5, 1e5]
    ax = axes[1]
    t, y_true, _ = _predict_seed42("rober_stiff", "ms_ercfc", sample_idx=0)
    mask = t > 0
    ax.plot(t[mask], y_true[mask, 1] * 1e5, color="black", linewidth=2.2, label="Radau Ground Truth", zorder=10)
    for m in compare_models:
        _, _, yp = _predict_seed42("rober_stiff", m, sample_idx=0)
        st = MODEL_STYLE[m]
        lw = 2.0 if m == "ms_ercfc" else 1.25
        ls = "-" if m == "ms_ercfc" else "--"
        ax.plot(t[mask], yp[mask, 1] * 1e5, color=st["color"], linewidth=lw, linestyle=ls, alpha=0.92, label=st["label"])
    ax.set_xscale("log")
    ax.set_ylim(-0.15, 4.45)
    ax.set_title(r"(b) Robertson Stiff Chemical Kinetics Canonical IC $(1, 0, 0)$ — Trace Radical $y_2(t)$ ($\times 10^{-5}$) over 10 Decades")
    ax.set_xlabel("Time $t$ (log scale)")
    ax.set_ylabel(r"$y_2(t) \times 10^5$")
    ax.legend(loc="upper right", ncol=5, fontsize=8.0)

    # Panel C: Externally forced Hodgkin-Huxley spiking membrane voltage V(t)
    ax = axes[2]
    t, y_true, _ = _predict_seed42("hh_stiff_forced", "ms_ercfc", sample_idx=5)
    ax.plot(t, y_true[:, 0], color="black", linewidth=2.2, label="Radau Ground Truth", zorder=10)
    for m in ["dfa_cfn", "node_explicit", "ms_eicfc", "ms_ercfc"]:
        _, _, yp = _predict_seed42("hh_stiff_forced", m, sample_idx=5)
        st = MODEL_STYLE[m]
        lw = 2.0 if m == "ms_ercfc" else 1.25
        ls = "-" if m == "ms_ercfc" else "--"
        ax.plot(t, yp[:, 0], color=st["color"], linewidth=lw, linestyle=ls, alpha=0.92, label=st["label"])
    ax.set_ylim(-85, 42)
    ax.set_title("(c) Forced Hodgkin–Huxley 4D Neuron — Membrane Voltage $V(t)$ (mV) under Irregular Pulse Trains")
    ax.set_xlabel("Time $t$ (ms)")
    ax.set_ylabel("Membrane Potential $V$ (mV)")
    ax.legend(loc="upper right", ncol=5, fontsize=8.0)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig3_stiff_rollouts.png"), dpi=220)
    plt.close(fig)


def fig4_unified_p1_p2_parity(audit: Dict) -> None:
    """2-panel figure: (a) Phase 1 non-regression comparison; (b) 10-task param + 6-task runtime parity."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    p1_sum = audit["phase1_regression_summary"]
    p1_tt = audit["phase1_regression_ttests"]
    x = np.arange(len(BENCHMARK_ORDER))
    w = 0.25

    for idx, (m, col, lbl) in enumerate([
        ("dfa_cfn", MODEL_STYLE["dfa_cfn"]["color"], "DFA-CfN (2026)"),
        ("ms_eicfc", MODEL_STYLE["ms_eicfc"]["color"], "MS-EICfC (Phase 1)"),
        ("ms_ercfc", MODEL_STYLE["ms_ercfc"]["color"], "MS-ER-CfC (Unified)"),
    ]):
        ratios = []
        for bname in BENCHMARK_ORDER:
            spec = BENCHMARKS[bname]
            ref = p1_sum[bname]["ms_eicfc"]["primary"]["mean"]
            val = p1_sum[bname][m]["primary"]["mean"]
            score = (val / ref) if spec.higher_is_better else (ref / max(val, 1e-12))
            ratios.append(min(score, 1.25))
        bars = ax1.bar(x + (idx - 1) * w, ratios, w, color=col, edgecolor="black", linewidth=0.6, label=lbl)
        if m == "ms_ercfc":
            for bar, bname, sc in zip(bars, BENCHMARK_ORDER, ratios):
                entry = p1_tt[bname]["ms_ercfc_vs_ms_eicfc"]
                vd_holm = entry.get("verdict_holm_fwer", entry["verdict"])
                vd_raw = entry["verdict"]
                if vd_holm == "significant_win":
                    tag = "win"
                elif vd_holm == "statistical_tie":
                    tag = "tie*" if vd_raw == "significant_regression" else "tie"
                else:
                    tag = "reg"
                ax1.text(
                    bar.get_x() + bar.get_width() / 2, sc + 0.015,
                    f"{sc:.2f}\n({tag})", ha="center", va="bottom", fontsize=7.0,
                    fontweight="bold", color="#005540",
                )

    ax1.axhline(1.0, color="black", linestyle=":", linewidth=1.1, label="Phase-1 Parity (1.00)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([P1_SHORT[b] for b in BENCHMARK_ORDER], fontsize=8.0)
    ax1.set_ylim(0.0, 1.27)
    ax1.set_ylabel("Relative Score vs. Phase-1 MS-EICfC (higher is better)")
    ax1.set_title("(a) Phase 1 Sampling-Stiffness Non-Regression (All 6 Locked Tasks)")
    ax1.legend(loc="lower right", fontsize=7.8)

    # Panel (b): Parameter ratio (all 10 tasks) & isolated 5x32 runtime ratio (all 6 Phase 1 tasks)
    rt_b = audit["isolated_phase1_runtime_parity"]["benchmarks"]
    t3_sum = audit["tier3_summary"]
    all_labels = [P1_SHORT[b].split("\n")[0] for b in BENCHMARK_ORDER] + [
        "VDP", "ROBER", "POLLU", "HH"
    ]
    param_ratios = np.array(
        [rt_b[b]["param_ratio_over_dfa"] for b in BENCHMARK_ORDER]
        + [
            t3_sum[b]["ms_ercfc"]["param_count"] / t3_sum[b]["dfa_cfn"]["param_count"]
            for b in P2_BENCHMARK_ORDER
        ]
    )
    rt_ratios = np.array([rt_b[b]["ms_ercfc_over_dfa_ratio"] for b in BENCHMARK_ORDER] + [np.nan] * 4)

    x2 = np.arange(len(all_labels))
    w2 = 0.36
    valid_rt = ~np.isnan(rt_ratios)
    param_x = np.where(valid_rt, x2 - w2 / 2, x2)
    ax2.bar(
        param_x, param_ratios, w2, color="#2ca02c", alpha=0.88,
        edgecolor="black", linewidth=0.6, label="Param Ratio (≤ 1.05× limit)"
    )
    ax2.bar(
        x2[valid_rt] + w2 / 2, rt_ratios[valid_rt], w2, color="#1f77b4", alpha=0.88,
        edgecolor="black", linewidth=0.6, label="5×32 Epoch Time Ratio (≤ 1.25× limit)"
    )
    ax2.axhline(1.05, color="#2ca02c", linestyle="--", linewidth=1.2, label="Param Parity Cap (1.05×)")
    ax2.axhline(1.25, color="#d62728", linestyle="--", linewidth=1.2, label="Runtime Parity Cap (1.25×)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(all_labels, rotation=28, ha="right", fontsize=8.0)
    ax2.set_ylim(0.0, 1.44)
    ax2.set_ylabel("Ratio vs. Matched Standalone DFA-CfN")
    ax2.set_title("(b) Strict Parameter (10 Tasks) & Idle-CPU Runtime Parity (6 Tasks)")
    ax2.legend(loc="upper right", fontsize=7.6)

    fig.text(
        0.012, 0.01,
        "*XOR Std: MS-ER-CfC 98.52% vs Phase-1 MS-EICfC 99.37% (raw paired p = 0.0336; 6-task Holm–Bonferroni FWER p = 0.1345; beats CfC 97.59% & DFA-CfN 59.62%).",
        fontsize=7.5, color="#333333",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(os.path.join(OUT_DIR, "fig4_unified_p1_p2_parity.png"), dpi=220)
    plt.close(fig)


def fig5_ablations_and_diagnostics(audit: Dict) -> None:
    """3-panel figure: (a) Decoupled ablations; (b) Forward-AD log-dt sensitivity; (c) Gate dead-zone."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2), gridspec_kw={"width_ratios": [1.22, 1.0, 1.0]})

    # Panel (a): Relative NRMSE increase when each decoupled component is ablated
    ab = audit["tier3_ablations"]
    ab_keys = [
        ("ms_ercfc_no_qssa", "No Tikhonov–Fenichel QSSA", "#d62728"),
        ("ms_ercfc_no_radau", "No IMEX-Radau", "#ff7f0e"),
        ("ms_ercfc_no_input_gate", "No Input-Gated Imp.", "#9467bd"),
        ("ms_ercfc_no_wide_spec", "No Wide Spectrum", "#1f77b4"),
    ]
    x = np.arange(len(P2_BENCHMARK_ORDER))
    w = 0.19
    for idx, (mkey, lbl, col) in enumerate(ab_keys):
        pct_deltas = []
        for bname in P2_BENCHMARK_ORDER:
            full_v = ab[bname]["ms_ercfc"]["nrmse"]["mean"]
            abl_v = ab[bname][mkey]["nrmse"]["mean"]
            pct_deltas.append(100.0 * (abl_v - full_v) / max(full_v, 1e-12))
        bars = ax1.bar(
            x + (idx - 1.5) * w, pct_deltas, w, color=col, edgecolor="black", linewidth=0.5, label=lbl
        )
        for bar, val in zip(bars, pct_deltas):
            va = "bottom" if val >= 0 else "top"
            off = 0.8 if val >= 0 else -1.0
            ax1.text(
                bar.get_x() + bar.get_width() / 2, val + off, f"{val:+.1f}%",
                ha="center", va=va, fontsize=6.5, rotation=90 if abs(val) > 12 else 0,
            )

    ax1.axhline(0.0, color="black", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["VDP\n(Nominal)", "ROBER\n(Nominal)", "POLLU\n(Nominal)", "HH Forced\n(Nominal)"], fontsize=8.3)
    ax1.set_ylim(-9.0, 52.0)
    ax1.set_ylabel("Test NRMSE Degradation When Ablated (%)\n(positive = component improves accuracy)")
    ax1.set_title("(a) Decoupled Phase 2 Ablations (5-Seed Mean)")
    ax1.legend(loc="upper right", fontsize=7.4)

    diag_r = audit["tier3_diagnostics"]["rober_stiff"]
    decades = [label for label, _, _ in P2_DT_DECADE_EDGES]

    # Panel (b): Exact forward-mode AD log-dt sensitivity across all 10 Robertson decades
    for m in ["cfc_2022", "ms_eicfc", "ms_ercfc"]:
        sn_dict = diag_r[m]["log_dt_sensitivity_by_decade"]
        xs, ys = [], []
        for di, dec in enumerate(decades):
            if dec in sn_dict and sn_dict[dec]["mean"] is not None:
                xs.append(di)
                ys.append(sn_dict[dec]["mean"])
        st = MODEL_STYLE[m]
        ax2.plot(
            xs, ys, marker=st["marker"], color=st["color"],
            linewidth=2.3 if m == "ms_ercfc" else 1.6,
            markersize=8.0 if m == "ms_ercfc" else 5.5,
            label=st["label"],
        )
    ax2.set_xticks(range(len(decades)))
    ax2.set_xticklabels(decades, rotation=30, fontsize=7.8)
    ax2.set_ylim(-0.04, 1.22)
    ax2.set_xlabel(r"Gap Decade $\Delta t$ (Robertson $[10^{-5}, 10^5]$)")
    ax2.set_ylabel(r"Exact Forward-AD $\|\partial \hat{y}/\partial \ln \Delta t\| / \|\hat{y}\|$")
    ax2.set_title(r"(b) Exact Forward-AD Log-$\Delta t$ Sensitivity")
    ax2.legend(loc="upper left", fontsize=7.8)

    # Panel (c): Apples-to-apples gate dead-zone rate (g*(1-g) < 0.01)
    for m in ["cfc_2022", "dfa_cfn", "ms_eicfc", "ms_ercfc"]:
        dz_dict = diag_r[m]["dead_zone_by_decade"]
        xs, ys = [], []
        for di, dec in enumerate(decades):
            if dec in dz_dict and dz_dict[dec]["mean"] is not None:
                xs.append(di)
                ys.append(100.0 * dz_dict[dec]["mean"])
        st = MODEL_STYLE[m]
        ax3.plot(
            xs, ys, marker=st["marker"], color=st["color"],
            linewidth=2.3 if m == "ms_ercfc" else 1.6,
            markersize=8.0 if m == "ms_ercfc" else 5.5,
            label=st["label"],
        )

    ax3.annotate(
        "Theorem 3:\n$c_0\\to 1$ identity\n(4× higher AD sens.)",
        xy=(0, 88.3), xytext=(1.1, 86.0),
        arrowprops=dict(arrowstyle="->", color="#008060", lw=1.0),
        fontsize=7.2, color="#005540",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#eefaf5", edgecolor="#008060", alpha=0.9),
    )
    ax3.set_xticks(range(len(decades)))
    ax3.set_xticklabels(decades, rotation=30, fontsize=7.8)
    ax3.set_ylim(0, 108)
    ax3.set_xlabel(r"Gap Decade $\Delta t$ (Robertson $[10^{-5}, 10^5]$)")
    ax3.set_ylabel(r"Gate Boundary Rate (% of $g(1-g)<0.01$)")
    ax3.set_title(r"(c) Gate Boundary Behavior Across 10 Decades")
    ax3.legend(loc="lower right", fontsize=7.6)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig5_p2_ablations_diagnostics.png"), dpi=220)
    plt.close(fig)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    _setup_rc()
    with open(AUDIT_PATH) as f:
        audit = json.load(f)

    fig1_tier3_comparison(audit)
    print("Generated fig1_tier3_comparison.png", flush=True)
    fig2_pareto_speedup(audit)
    print("Generated fig2_pareto_speedup.png", flush=True)
    fig3_stiff_rollouts()
    print("Generated fig3_stiff_rollouts.png", flush=True)
    fig4_unified_p1_p2_parity(audit)
    print("Generated fig4_unified_p1_p2_parity.png", flush=True)
    fig5_ablations_and_diagnostics(audit)
    print("Generated fig5_p2_ablations_diagnostics.png", flush=True)


if __name__ == "__main__":
    main()
