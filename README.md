# MS-ER-CfC: Unifying Sampling Stiffness and Intrinsic ODE Stiffness in a Solver-Free Closed-Form Continuous-Time Cell

Official code, SHA-256-locked benchmark suite, 5-seed experimental logs, automated verification audits, and manuscript for **MS-ER-CfC** (*Multi-Scale Exponential-Rosenbrock Closed-Form Continuous-Time Cell*).

- **Manuscript (PDF):** [`paper/main.pdf`](paper/main.pdf) (LaTeX source: [`paper/main.tex`](paper/main.tex), [`paper/references.bib`](paper/references.bib))
- **Technical Report (Phase 2 Unified Audit):** [`reports/technical_report_p2.md`](reports/technical_report_p2.md)
- **Publication Figures:** [`figures_p2/`](figures_p2/)
- **Repository:** <https://github.com/stiff-neural-dynamics/ms-ercfc>

---

## Overview

Irregular continuous-time sequence modeling confronts two orthogonal forms of stiffness:

1. **Sampling Stiffness ($\Delta t \in [10^{-3}, 10^2]$):** Inter-event intervals span five or more orders of magnitude within the same trajectory (micro-bursts mixed with long silent gaps), causing floating-point underflow, non-injective folding, and gate saturation in existing closed-form cells (`CfC`, `DFA-CfN`).
2. **Intrinsic ODE Stiffness ($\kappa_J \in [10^3, 10^8]$):** Coupled fast and slow physical dynamics exhibit extreme Jacobian eigenvalue ratios—such as relaxation jumps, trace quasi-steady-state radicals spanning 10 time decades, and all-or-none spiking—causing explicit ODE solvers (`ODE-LSTM`, `NODE-Exp`) to blow up or hit NFE caps and implicit solvers (`NODE-SDIRK2`) to incur high CPU latency and trace-species collapse.

**`MS-ER-CfC`** (`src/models/ms_ercfc.py`) unifies both regimes in a **single standalone, strictly black-box, solver-free, $O(1)$-per-step closed-form recurrent cell** (zero physics equations, zero numerical ODE solvers, zero LSTM/GRU mixed-memory wrappers, and zero sequence-wide attention or convolutions), combining:

- **10-Decade Laplace–Haar Co-Rotating FOH Backbone** in pure-`float32` split real/imaginary layout ($\rho_m \in [-12.5, 9.5]$, supporting $\kappa_J > 3.5 \times 10^9$ without `float32` subnormal stalls).
- **Two-Stage Tikhonov–Fenichel QSSA Slow-Manifold Filtering & Causal Pointwise Algebraic Immersion** for curved slow-manifold representation without cross-timestep mixing.
- **Symmetric Calibrated Strang-Split Padé-(0,1) Stiffness–Impulse Resolvents** guaranteeing unconditional Lyapunov ball invariance (Theorem 1), monotonic Padé-(0,2) L-stability with $O(a^{-2})$ QSSA projection (Theorem 2), and unconditional autonomous $\Delta t \to 0^+$ flow continuity (Theorem 3).

---

## Verified 5-Seed Headline Results

All numbers below are pulled directly from [`results_p2/audit_summary_p2.json`](results_p2/audit_summary_p2.json) and [`results_p2/verification_report_p2.json`](results_p2/verification_report_p2.json) across 5 fixed seeds `[42, 137, 256, 1024, 2025]` with **0 NaN/Inf events** for `MS-ER-CfC`.

### 1. Tier 3 Stiff Dynamical Systems (True Open-Loop Rollout, Test NRMSE $\downarrow$)

| Model | `vdp_stiff` ($\kappa_J \sim 10^4\text{--}10^6$) | `rober_stiff` ($\kappa_J \approx 5.4\times 10^8$) | `pollu_stiff` ($\kappa_J \ge 10^6$) | `hh_stiff_forced` ($\kappa_J \approx 8.2\times 10^3$) | CPU Speedup vs. `MS-ER-CfC` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `CfC` (2022) | $0.5516 \pm 0.0132$ | $0.0557 \pm 0.0059$ | $0.4408 \pm 0.0342$ | $0.3929 \pm 0.0047$ | $1.0\times\text{--}1.2\times$ slower |
| `DFA-CfN` (2026) | $0.7610 \pm 0.0150$ | $0.0416 \pm 0.0024$ | $0.0714 \pm 0.0035$ | $0.6331 \pm 0.0032$ | $1.2\times\text{--}1.3\times$ slower |
| `MS-EICfC` (Phase 1) | $0.1645 \pm 0.0117$ | $0.0106 \pm 0.0005$ | $0.0473 \pm 0.0027$ | $0.2648 \pm 0.0034$ | $1.0\times\text{--}1.1\times$ slower |
| `ODE-LSTM` (RK4) | $0.2651 \pm 0.0034$ | $1598.5 \pm 218.5^*$ | $0.1299 \pm 0.0771$ | $0.3026 \pm 0.0144$ | $4.2\times\text{--}4.9\times$ slower |
| `NODE-Exp` (`dopri5`) | $0.1889 \pm 0.0059$ | $1.6833 \pm 0.8848$ | $0.5696 \pm 0.0158$ | $0.2342 \pm 0.0103$ | **$25.0\times\text{--}72.6\times$ slower** |
| `NODE-SDIRK2` (Implicit) | $0.2477 \pm 0.0120$ | $0.5554 \pm 0.1253$ | $0.3038 \pm 0.0049$ | $0.6751 \pm 0.2767$ | **$12.3\times\text{--}18.9\times$ slower** |
| **`MS-ER-CfC` (Unified)** | **$0.1464 \pm 0.0073$** | **$0.0082 \pm 0.0002$** | **$0.0305 \pm 0.0012$** | **$0.2187 \pm 0.0140$** | **$1.0\times$ ($0.32\text{--}0.52$ ms/traj)** |

*\*Verbatim `ODE-LSTM` incurred 15 RK4 training gradient overflows on `rober_stiff`. Paired 5-seed $t$-tests confirm `MS-ER-CfC` significantly beats all 6 baselines on `rober_stiff` ($p = 0.0015$ vs. `MS-EICfC`) and `hh_stiff_forced` ($p \le 0.0351$), while tying `MS-EICfC` nominally on `vdp_stiff` ($p = 0.0929$) and high-variance `ODE-LSTM` on `pollu_stiff` ($p = 0.0612$; $p = 0.0002$ vs. `MS-EICfC`).*

### 2. Phase 1 Sampling-Stiffness Non-Regression & Parity (All 6 Locked Benchmarks)

| Benchmark | Metric | `CfC` (2022) | `DFA-CfN` (2026) | `MS-EICfC` (Phase 1) | **`MS-ER-CfC` (Unified)** | Paired $p$ / $p_{\text{Holm}}$ vs. Phase 1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `xor_standard` | Acc $\uparrow$ | `0.97590` | `0.59615` | `0.99370` | **`0.98520 ± 0.00512`** | $0.0336$ / $0.1345$ (tie$^\dagger$) |
| `xor_multiscale` | Acc $\uparrow$ | `0.50220` | `0.50785` | `0.99995` | **`0.99990 ± 0.00020`** | $0.7040$ / $1.0000$ (tie) |
| `oscillator_multiscale` | MSE $\downarrow$ | `0.01122` | `0.13608` | `0.00418` | **`0.00414 ± 0.00003`** | $0.3524$ / $1.0000$ (tie) |
| `walker2d_standard` | MSE $\downarrow$ | `0.75661` | `0.85543` | `0.75556` | **`0.68755 ± 0.01387`** | **$0.0010$ / $0.0048$ ($-9.0\%$)** |
| `walker2d_bursty` | MSE $\downarrow$ | `1.18565` | `1.31059` | `1.14078` | **`1.03933 ± 0.01614`** | **$0.0002$ / $0.0012$ ($-8.9\%$)** |
| `physionet2012` | AUC $\uparrow$ | `0.82947` | `0.83013` | `0.83039` | **`0.83194 ± 0.00330`** | $0.6887$ / $1.0000$ (tie) |

- **Strict Parity:** Parameter count ratios across all 10 tasks lie in **$[0.9728\times, 1.0290\times] \le 1.05\times$ `DFA-CfN`**; isolated idle-CPU $5\times 32$ epoch runtime ratios across all 6 Phase 1 tasks lie in **$[0.911\times, 1.236\times] \le 1.25\times$ `DFA-CfN`**.
- *$^\dagger$On `xor_standard`, `MS-ER-CfC` outperforms `CfC` (`97.59%`) and `DFA-CfN` (`59.62%`) and passes 6-task Holm–Bonferroni non-regression ($p_{\text{Holm}} = 0.1345$), with a $-0.85$ pp raw difference ($p = 0.0336$) vs. Phase 1 `MS-EICfC` analyzed in Section 8 of [`paper/main.pdf`](paper/main.pdf).*

---

## Repository Layout

```text
.
├── paper/                          # Publication-ready TMLR manuscript (main.tex, references.bib, main.pdf)
├── src/
│   ├── models/
│   │   ├── ms_ercfc.py             # Unified MS-ER-CfC cell (pure-float32, solver-free, O(1)/step)
│   │   ├── ms_eicfc.py             # Phase 1 MS-EICfC cell (sampling stiffness)
│   │   ├── cfc_2022.py             # Standalone CfC (2022) baseline
│   │   ├── dfa_cfn.py              # Standalone DFA-CfN (2026) baseline
│   │   └── p2_baselines.py         # ODE-LSTM, NODE-Exp (dopri5), NODE-SDIRK2 (implicit)
│   ├── benchmark/                  # Locked Phase 1 benchmark suite (Tier 1 & Tier 2)
│   ├── benchmark_p2/               # Locked Phase 2 stiff benchmark suite (Tier 3)
│   └── scripts/                    # Experiment runners, diagnostics, figure generators, and verifiers
├── tests/                          # 21 unit tests (baseline exactness, RHS parity, Theorems 1–3)
├── results/                        # Phase 1 SHA-256 lock, 165-run logs, and audit summary
├── results_p2/                     # Phase 2 SHA-256 lock, 250-run logs, audit & verification reports
├── figures/                        # Phase 1 figures
├── figures_p2/                     # Phase 2 publication figures (embedded in paper/main.pdf)
├── reports/
│   ├── technical_report.md         # Phase 1 technical report
│   └── technical_report_p2.md      # Unified Phase 1 + Phase 2 technical report
├── reference/ & reference_p2/      # Read-only upstream reference implementations
└── requirements_p2.txt             # Exact pinned Python environment
```

---

## Quick-Start Setup & Verification

```bash
# 1. Clone and create virtual environment (Python 3.12)
git clone https://github.com/stiff-neural-dynamics/ms-ercfc.git
cd ms-ercfc
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements_p2.txt

# 2. Run all 21 unit tests (baseline wrappers, ROBER/POLLU RHS equivalence, Theorems 1–3)
pytest -v tests/

# 3. Verify Phase 1 and Phase 2 SHA-256 referee locks, parity, and completeness
python -m src.scripts.verify_all --proposed ms_eicfc
python -m src.scripts.verify_p2
```

*(Note: Gitignored datasets under `data/` are regenerated automatically by the benchmark loaders and verified against `results/referee_lock.json` and `results_p2/referee_lock_p2.json`.)*

---

## Citation & License

If you use this code or benchmark suite, please cite the accompanying manuscript in [`paper/main.pdf`](paper/main.pdf).
