"""Generate publication-quality figures directly from logged JSON run outputs."""

import json
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.benchmark.config import BENCHMARK_ORDER, BENCHMARKS, FIXED_SEEDS

FIG_DIR = "figures"
RESULTS_DIR = "results"

MODEL_LABELS = {
    "cfc_2022": "CfC (2022)",
    "dfa_cfn": "DFA-CfN (2026)",
    "ms_eicfc": "MS-EICfC (Ours)",
}
MODEL_COLORS = {
    "cfc_2022": "#4C72B0",
    "dfa_cfn": "#DD8452",
    "ms_eicfc": "#2CA02C",
}
ABLATION_LABELS = {
    "ms_eicfc": "MS-EICfC (Full)",
    "ms_eicfc_no_foh": "w/o FOH (phi_1 -> ZOH)",
    "ms_eicfc_no_rot": "w/o SO(2) Rotation",
    "ms_eicfc_no_haar": "w/o Haar Spectral Init",
    "ms_eicfc_no_laplace": "w/o Laplace-FiLM Probe",
    "ms_eicfc_no_impulse": "w/o Event Impulse Split",
}
DECADES = ["1e-3", "1e-2", "1e-1", "1e0", "1e1", "1e2"]
DECADE_X = np.array([1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2])


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.8,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 220,
        }
    )


def load_seed_runs(benchmark: str, model: str, seeds=FIXED_SEEDS) -> List[Dict]:
    runs = []
    for s in seeds:
        p = os.path.join(RESULTS_DIR, benchmark, model, f"seed_{s}.json")
        if os.path.isfile(p):
            with open(p) as f:
                runs.append(json.load(f))
    return runs


def fig1_benchmark_comparison() -> None:
    models = ["cfc_2022", "dfa_cfn", "ms_eicfc"]
    titles = {
        "xor_standard": "T1.1a: Event-XOR (Std)\nAccuracy (higher better)",
        "xor_multiscale": "T1.1b: Event-XOR [1e-3, 1e2]\nAccuracy (higher better)",
        "oscillator_multiscale": "T1.2: Oscillator [1e-3, 1e2]\nTest MSE (lower better)",
        "walker2d_standard": "T2.3a: Walker2d (Std)\nTest MSE (lower better)",
        "walker2d_bursty": "T2.3b: Walker2d (Bursty)\nTest MSE (lower better)",
        "physionet2012": "T2.4: PhysioNet 2012\nTest ROC-AUC (higher better)",
    }

    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.9))
    axes_flat = axes.flatten()

    for idx, bname in enumerate(BENCHMARK_ORDER):
        ax = axes_flat[idx]
        spec = BENCHMARKS[bname]
        means, stds, colors, labels = [], [], [], []
        for m in models:
            runs = load_seed_runs(bname, m)
            vals = [r["test_metrics"][spec.primary_metric] for r in runs]
            means.append(float(np.mean(vals)) if vals else 0.0)
            stds.append(float(np.std(vals)) if vals else 0.0)
            colors.append(MODEL_COLORS[m])
            labels.append(MODEL_LABELS[m])

        x = np.arange(len(models))
        bars = ax.bar(
            x,
            means,
            yerr=stds,
            capsize=4,
            color=colors,
            edgecolor="black",
            linewidth=0.7,
            alpha=0.92,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=12, ha="right")
        ax.set_title(titles[bname], pad=8)

        if bname == "oscillator_multiscale":
            ax.set_yscale("log")
            ax.set_ylim(2e-3, max(means) * 2.8)
            ax.set_ylabel("Test MSE (log scale)")
        elif spec.primary_metric == "accuracy":
            ax.set_ylim(0.42, 1.11)
            ax.set_ylabel("Accuracy")
        elif spec.primary_metric == "roc_auc":
            ax.set_ylim(0.76, 0.865)
            ax.set_ylabel("ROC-AUC")
        else:
            ax.set_ylim(0.0, max(means) * 1.19)
            ax.set_ylabel("Test MSE")

        for bar, mu, sd in zip(bars, means, stds):
            h = bar.get_height()
            if bname in ("oscillator_multiscale", "walker2d_standard", "physionet2012"):
                txt = f"{mu:.4f}"
            else:
                txt = f"{mu:.3f}"
            if bname == "oscillator_multiscale":
                y_pos = (h + sd) * 1.18
            else:
                y_pos = h + sd + (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.025
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                txt,
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    fig.suptitle(
        "5-Seed Benchmark Performance Across Multi-Scale Irregular Time-Series Suite",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(os.path.join(FIG_DIR, "fig1_benchmark_comparison.png"), dpi=220)
    plt.close(fig)


def fig2_decade_diagnostics() -> None:
    models = ["cfc_2022", "dfa_cfn", "ms_eicfc"]
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7))

    # Panel A: Oscillator per-decade MSE
    ax = axes[0]
    for m in models:
        runs = load_seed_runs("oscillator_multiscale", m)
        if not runs:
            continue
        mu_dec, sd_dec = [], []
        for dec in DECADES:
            vs = [r["test_metrics"]["by_decade"][dec]["mse"] for r in runs]
            mu_dec.append(np.mean(vs))
            sd_dec.append(np.std(vs))
        ax.plot(
            DECADE_X,
            mu_dec,
            marker="o",
            linewidth=2.2,
            color=MODEL_COLORS[m],
            label=MODEL_LABELS[m],
        )
        ax.fill_between(
            DECADE_X,
            np.maximum(np.array(mu_dec) - np.array(sd_dec), 1e-7),
            np.array(mu_dec) + np.array(sd_dec),
            color=MODEL_COLORS[m],
            alpha=0.16,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Inter-event time gap dt (decade)")
    ax.set_ylabel("Per-decade Test MSE (log)")
    ax.set_title("(a) Oscillator Tracking Error by dt Decade")
    ax.legend(loc="upper left")

    audit_path = os.path.join(RESULTS_DIR, "audit_summary.json")
    audit = None
    if os.path.isfile(audit_path):
        with open(audit_path) as f:
            audit = json.load(f)

    # Panel B: Apples-to-apples gate dead-zone rate g*(1-g) < 0.01 across 6 decades
    ax = axes[1]
    for m in models:
        if audit is not None:
            src_b = audit["oscillator_checkpoint_audit"]["dead_zone_apples_to_apples_g_times_1_minus_g_lt_0.01"][m]
            mu_s = [src_b[dec]["mean"] for dec in DECADES]
            sd_s = [src_b[dec]["std"] for dec in DECADES]
        else:
            runs = load_seed_runs("oscillator_multiscale", m)
            if not runs:
                continue
            mu_s, sd_s = [], []
            for dec in DECADES:
                vs = [
                    r["diagnostics"]["saturation_probe_by_decade"][dec]["dead_zone_rate"]
                    for r in runs
                ]
                mu_s.append(np.mean(vs))
                sd_s.append(np.std(vs))
        ax.plot(
            DECADE_X,
            mu_s,
            marker="s",
            linewidth=2.2,
            color=MODEL_COLORS[m],
            label=MODEL_LABELS[m],
        )
        ax.fill_between(
            DECADE_X,
            np.clip(np.array(mu_s) - np.array(sd_s), 0, 1),
            np.clip(np.array(mu_s) + np.array(sd_s), 0, 1),
            color=MODEL_COLORS[m],
            alpha=0.16,
        )
    ax.set_xscale("log")
    ax.set_ylim(-0.04, 1.05)
    ax.set_xlabel("Probe dt (decade)")
    ax.set_ylabel("Gate Dead-Zone Rate (g(1 - g) < 0.01)")
    ax.set_title("(b) Apples-to-Apples Gate Dead-Zone Rate")
    ax.legend(loc="upper left")

    # Panel C: Exact forward-AD log-dt sensitivity ||dh / d(ln dt)|| / ||h||
    ax = axes[2]
    for m in models:
        if audit is not None:
            src_c = audit["oscillator_checkpoint_audit"]["forward_ad_log_dt_sensitivity_relative"][m]
            mu_l = [src_c[dec]["mean"] for dec in DECADES]
            sd_l = [src_c[dec]["std"] for dec in DECADES]
        else:
            runs = load_seed_runs("oscillator_multiscale", m)
            if not runs:
                continue
            mu_l, sd_l = [], []
            for dec in DECADES:
                vs = [
                    r["diagnostics"]["saturation_probe_by_decade"][dec]["log_dt_sensitivity"]
                    for r in runs
                ]
                mu_l.append(np.mean(vs))
                sd_l.append(np.std(vs))
        mu_arr = np.maximum(np.array(mu_l), 1e-6)
        sd_arr = np.array(sd_l)
        ax.plot(
            DECADE_X,
            mu_arr,
            marker="^",
            linewidth=2.2,
            color=MODEL_COLORS[m],
            label=MODEL_LABELS[m],
        )
        ax.fill_between(
            DECADE_X,
            np.maximum(mu_arr - sd_arr, 1e-6),
            mu_arr + sd_arr,
            color=MODEL_COLORS[m],
            alpha=0.14,
        )
    ax.annotate(
        "DFA-CfN exact 0\n(underflow floor)",
        xy=(1e-2, 1.2e-6),
        xytext=(2.5e-3, 4e-5),
        fontsize=8,
        color="#B85D19",
        arrowprops=dict(arrowstyle="->", color="#B85D19", lw=1.0),
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(5e-7, 14.0)
    ax.set_xlabel("Probe dt (decade)")
    ax.set_ylabel("Exact AD Log-dt Sensitivity ||dh/d(ln dt)|| / ||h||")
    ax.set_title("(c) Active Log-Time Sensitivity Across Decades")
    ax.legend(loc="lower right")

    fig.suptitle(
        "Mechanistic Diagnostics Across Six Orders of Magnitude of dt (5-Seed Mean +/- Std)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_decade_diagnostics.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig3_gradient_flow() -> None:
    models = ["cfc_2022", "dfa_cfn", "ms_eicfc"]
    bmarks = ["xor_multiscale", "oscillator_multiscale", "walker2d_bursty"]
    bnames_pretty = {
        "xor_multiscale": "XOR Multi-Scale",
        "oscillator_multiscale": "Oscillator Multi-Scale",
        "walker2d_bursty": "Walker2d Bursty",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.6))
    regimes = [("micro_1e-3", "Micro (1e-3)"), ("medium_1e0", "Med (1e0)"), ("gap_1e2", "Gap (1e2)")]

    for idx, bname in enumerate(bmarks):
        ax = axes[idx]
        x = np.arange(len(regimes))
        width = 0.25
        for m_i, m in enumerate(models):
            runs = load_seed_runs(bname, m)
            if not runs:
                continue
            vals, lo_errs, hi_errs = [], [], []
            for r_key, _ in regimes:
                vs = [
                    r["diagnostics"]["gradient_flow"]["controlled_probe"][r_key]["early_to_late_grad_ratio"]
                    for r in runs
                ]
                mu = float(np.mean(vs))
                sd = float(np.std(vs))
                vals.append(max(mu, 1e-4))
                lo_errs.append(min(sd, mu * 0.65))
                hi_errs.append(sd)
            ax.bar(
                x + (m_i - 1) * width,
                vals,
                width,
                yerr=[lo_errs, hi_errs],
                capsize=3,
                color=MODEL_COLORS[m],
                edgecolor="black",
                linewidth=0.6,
                label=MODEL_LABELS[m],
            )
        ax.set_xticks(x)
        ax.set_xticklabels([r[1] for r in regimes])
        ax.set_yscale("log")
        ax.axhline(1.0, color="gray", linestyle=":", linewidth=1.1, alpha=0.8)
        ax.set_ylabel("Early-to-Late ||dL/dh_t|| Ratio (log)")
        ax.set_title(f"{bnames_pretty[bname]}\nTemporal Gradient Retention")
        if idx == 0:
            ax.legend(loc="upper left")

    fig.suptitle(
        "Gradient Flow Preservation Across Micro-Burst vs. Large-Gap Timescales (5-Seed Mean +/- Std)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_gradient_flow.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig4_zeroshot_dt_shift() -> None:
    models = ["cfc_2022", "dfa_cfn", "ms_eicfc"]
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.6))

    panels = [
        ("oscillator_multiscale", "Oscillator Tracking (MSE, lower better)", "mse", True),
        ("xor_multiscale", "Multi-Scale XOR (Accuracy, higher better)", "accuracy", False),
        ("walker2d_bursty", "Walker2d Bursty (MSE, lower better)", "mse", False),
    ]
    shifts = [("5x_finer", "5x Finer\n(0.2x dt)"), ("nominal", "Nominal\n(1.0x dt)"), ("5x_coarser", "5x Coarser\n(5.0x dt)")]

    for idx, (bname, title, metric, use_log) in enumerate(panels):
        ax = axes[idx]
        x = np.arange(len(shifts))
        width = 0.25
        for m_i, m in enumerate(models):
            runs = load_seed_runs(bname, m)
            if not runs:
                continue
            means, lo_errs, hi_errs = [], [], []
            for s_key, _ in shifts:
                if s_key == "nominal":
                    vs = [r["test_metrics"][metric] for r in runs]
                else:
                    vs = [r["zero_shot_dt_shift"][s_key][metric] for r in runs]
                mu = float(np.mean(vs))
                sd = float(np.std(vs))
                means.append(mu)
                lo_errs.append(min(sd, mu * 0.65) if use_log else sd)
                hi_errs.append(min(sd, 1.0 - mu) if metric == "accuracy" else sd)
            ax.bar(
                x + (m_i - 1) * width,
                means,
                width,
                yerr=[lo_errs, hi_errs],
                capsize=3,
                color=MODEL_COLORS[m],
                edgecolor="black",
                linewidth=0.6,
                label=MODEL_LABELS[m],
            )
        ax.set_xticks(x)
        ax.set_xticklabels([s[1] for s in shifts])
        if use_log:
            ax.set_yscale("log")
            ax.set_ylim(1.5e-3, 0.35)
        if metric == "accuracy":
            ax.set_ylim(0.4, 1.06)
        ax.set_ylabel(metric.upper())
        ax.set_title(title)
        if idx == 0:
            ax.legend(loc="upper left", framealpha=0.92)

    fig.suptitle(
        "Zero-Shot 5x Finer & 5x Coarser dt-Scale Shift Robustness (No Retraining)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_zeroshot_dt_shift.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig5_component_ablations() -> None:
    ablation_models = list(ABLATION_LABELS.keys())
    ablation_benchmarks = [
        ("xor_multiscale", "Multi-Scale XOR\nAccuracy (higher better)", "accuracy"),
        ("oscillator_multiscale", "Multi-Scale Oscillator\nTest MSE (lower better)", "mse"),
        ("walker2d_bursty", "Walker2d Bursty\nTest MSE (lower better)", "mse"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    palette = ["#2CA02C", "#1F77B4", "#FF7F0E", "#9467BD", "#D62728", "#8C564B"]

    for idx, (bname, title, metric) in enumerate(ablation_benchmarks):
        ax = axes[idx]
        means, lo_errs, hi_errs, labels, cols = [], [], [], [], []
        for m_i, m in enumerate(ablation_models):
            runs = load_seed_runs(bname, m)
            if not runs:
                continue
            vs = [r["test_metrics"][metric] for r in runs]
            mu = float(np.mean(vs))
            sd = float(np.std(vs))
            means.append(mu)
            lo_errs.append(sd)
            hi_errs.append(min(sd, 1.0 - mu) if metric == "accuracy" else sd)
            labels.append(ABLATION_LABELS[m])
            cols.append(palette[m_i % len(palette)])
        y_pos = np.arange(len(labels))
        ax.barh(
            y_pos,
            means,
            xerr=[lo_errs, hi_errs],
            capsize=3,
            color=cols,
            edgecolor="black",
            linewidth=0.6,
            alpha=0.92,
        )
        ax.set_yticks(y_pos)
        if idx == 0:
            ax.set_yticklabels(labels)
        else:
            ax.set_yticklabels([])
        ax.invert_yaxis()
        if bname == "xor_multiscale":
            ax.set_xlim(0.45, 1.04)
        elif bname == "oscillator_multiscale":
            ax.set_xlim(0.0038, 0.0056)
            ax.set_xticks([0.0040, 0.0045, 0.0050, 0.0055])
            ax.xaxis.set_major_formatter(plt.FormatStrFormatter("%.4f"))
        elif bname == "walker2d_bursty":
            ax.set_xlim(1.08, 1.25)
            ax.set_xticks([1.10, 1.14, 1.18, 1.22])
        ax.set_xlabel(metric.upper())
        ax.set_title(title)

    fig.suptitle(
        "Systematic 5-Seed Component Ablations of MS-EICfC Across Multi-Scale Benchmarks",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    audit_path = os.path.join(RESULTS_DIR, "audit_summary.json")
    if os.path.isfile(audit_path):
        with open(audit_path) as f:
            dec_xor = json.load(f)["decoupled_xor_multiscale_ablations"]["variants"]
        np_mu = dec_xor["no_phase_impulse"]["test_mean"]
        np_sd = dec_xor["no_phase_impulse"]["test_std"]
        zx_mu = dec_xor["zero_h0_xavier_phase"]["test_mean"]
        zx_sd = dec_xor["zero_h0_xavier_phase"]["test_std"]
        note = (
            f"Note: 'w/o SO(2) Rotation' & 'w/o Event Impulse Split' both disable coupled phase_x. "
            f"Decoupled XOR-MS audit (5 seeds): w/o phase_x only = {np_mu:.3f} +/- {np_sd:.3f}; "
            f"h0=0 + Xavier phase_x = {zx_mu:.3f} +/- {zx_sd:.3f} (2/5 seeds)."
        )
        fig.text(0.5, 0.01, note, ha="center", va="bottom", fontsize=8.4, style="italic", color="#333333")
        fig.tight_layout(rect=[0, 0.055, 1, 0.94])
    else:
        fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG_DIR, "fig5_component_ablations.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig6_theory_and_parity() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.9))

    # Panel A: Analytical log-time temporal sensitivity across [1e-3, 1e2]
    ax = axes[0]
    dts = np.logspace(-3, 2, 400)
    # DFA-CfN w(dt) = exp((1 + 2 ln dt)/dt)
    inv_dt = 1.0 / dts
    dfa_arg = np.clip(inv_dt * (1.0 - 2.0 * np.log(inv_dt)), -80.0, 20.0)
    dfa_w = np.exp(dfa_arg)
    dfa_w_norm = dfa_w / np.max(dfa_w)
    # CfC-2022 log-time derivative |d sigmoid(dt) / d(ln dt)| = dt * sigma(dt) * (1 - sigma(dt))
    cfc_g = 1.0 / (1.0 + np.exp(-dts))
    cfc_log_sens = dts * cfc_g * (1.0 - cfc_g)
    cfc_log_sens_norm = cfc_log_sens / np.max(cfc_log_sens)
    # MS-EICfC Haar spectral density: mean_m |d exp(-gamma_m dt) / d(ln dt)| = mean_m (gamma_m dt) exp(-gamma_m dt)
    gammas = np.logspace(-3.0, 2.5, 16)
    u = np.outer(dts, gammas)
    ms_sens = np.mean(u * np.exp(-u), axis=1)
    ms_sens_norm = ms_sens / np.max(ms_sens)

    ax.plot(
        dts,
        dfa_w_norm,
        color=MODEL_COLORS["dfa_cfn"],
        linewidth=2.3,
        label="DFA-CfN w(dt) [folded & fp32 0 for dt <= 0.048]",
    )
    ax.plot(
        dts,
        cfc_log_sens_norm,
        color=MODEL_COLORS["cfc_2022"],
        linewidth=2.3,
        linestyle="--",
        label="CfC-2022 |d sigma/d(ln dt)| [single-decade peak]",
    )
    ax.plot(
        dts,
        ms_sens_norm,
        color=MODEL_COLORS["ms_eicfc"],
        linewidth=2.6,
        label="MS-EICfC Haar spectral density [scale-invariant]",
    )
    ax.set_xscale("log")
    ax.set_ylim(-0.05, 1.18)
    ax.set_xlabel("Inter-event time gap dt")
    ax.set_ylabel("Normalized Log-Time Sensitivity / Kernel")
    ax.set_title("(a) Analytical Multi-Scale Temporal Sensitivity")
    ax.legend(loc="lower left", fontsize=8.3, framealpha=0.92)

    # Panel B: Parameter & Isolated Runtime Parity from verification_report.json
    ax = axes[1]
    ver_path = os.path.join(RESULTS_DIR, "verification_report.json")
    if os.path.isfile(ver_path):
        with open(ver_path) as f:
            ver = json.load(f)
        b_short = ["XOR-Std", "XOR-MS", "Osc-MS", "Walk-Std", "Walk-Bst", "Physio12"]
        p_ratios = [ver["parameter_parity"][b]["ratio"] for b in BENCHMARK_ORDER]
        rt_src = ver.get("isolated_runtime_parity") or ver.get("logged_runtime_parity")
        r_ratios = [rt_src[b].get("runtime_ratio", rt_src[b].get("ratio", 1.0)) for b in BENCHMARK_ORDER]

        x = np.arange(len(b_short))
        w = 0.36
        ax.bar(
            x - w / 2,
            p_ratios,
            w,
            color="#2CA02C",
            edgecolor="black",
            linewidth=0.6,
            label="Param Ratio (<= 1.05x)",
        )
        ax.bar(
            x + w / 2,
            r_ratios,
            w,
            color="#1F77B4",
            edgecolor="black",
            linewidth=0.6,
            label="Epoch Runtime Ratio (<= 1.25x)",
        )
        ax.axhline(1.05, color="#2CA02C", linestyle="--", linewidth=1.4, label="1.05x Param Cap")
        ax.axhline(1.25, color="#1F77B4", linestyle=":", linewidth=1.6, label="1.25x Runtime Cap")
        ax.set_xticks(x)
        ax.set_xticklabels(b_short, rotation=14)
        ax.set_ylim(0.0, 1.56)
        ax.set_ylabel("Ratio vs. Matched DFA-CfN")
        ax.set_title("(b) Strict Parameter & Wall-Clock Runtime Parity")
        ax.legend(loc="upper center", ncol=2, fontsize=8.0, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig6_theory_and_parity.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    _setup_style()
    fig1_benchmark_comparison()
    fig2_decade_diagnostics()
    fig3_gradient_flow()
    fig4_zeroshot_dt_shift()
    fig5_component_ablations()
    fig6_theory_and_parity()
    print(f"Generated all 6 publication-quality figures in {FIG_DIR}/")


if __name__ == "__main__":
    main()
