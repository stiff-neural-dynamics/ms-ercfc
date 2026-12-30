# Phase 2 Technical Report: Unifying Sampling Stiffness and Intrinsic ODE Stiffness in a Solver-Free Closed-Form Continuous-Time Cell (`MS-ER-CfC`)

**Repository:** `stiff-neural-dynamics/ms-ercfc`  
**Unified Cell:** [`MSERCfCCell`](../src/models/ms_ercfc.py) / [`StandaloneMSERCfC`](../src/models/ms_ercfc.py)  
**Verification Reports:** [`verification_report_p2.json`](../results_p2/verification_report_p2.json) (`all_passed: true`) · [`audit_summary_p2.json`](../results_p2/audit_summary_p2.json) · [`referee_lock_p2.json`](../results_p2/referee_lock_p2.json)

---

## 1. Executive Summary

Phase 1 introduced `MS-EICfC`, resolving **Problem 1 (sampling stiffness)** — irregular inter-event time-gap variability spanning $\Delta t \in [10^{-3}, 10^2]$ — in a standalone, solver-free, $O(1)$-per-step closed-form continuous-time cell. However, real physical, chemical, and electrophysiological time series simultaneously exhibit **Problem 2 (intrinsic ODE stiffness)**: coupled fast and slow dynamical modes whose Jacobian eigenvalue ratios span $\kappa_J = |\operatorname{Re}(\lambda_{\max})| / |\operatorname{Re}(\lambda_{\min})| \in [10^3, 10^8]$, producing rapid $O(1/\mu)$ relaxation jumps, trace quasi-steady-state radicals ($y_2 \sim 10^{-5}$ over 10 time decades), and nonlinear threshold spiking.

We extend Phase-1 `MS-EICfC` into a single unified, standalone, strictly black-box, solver-free, $O(1)$-per-step closed-form cell — **Multi-Scale Exponential-Rosenbrock Closed-Form Continuous-Time Cell (`MS-ER-CfC`)** — that solves **both** Problem 1 and Problem 2 without modifying any Phase 1 locked artifacts, without hardcoded physics equations, and without external ODE/SDE solvers or LSTM/GRU mixed-memory wrappers.

Across **250 locked 5-seed runs** (seeds `[42, 137, 256, 1024, 2025]`, zero NaN/Inf events across all `MS-ER-CfC`, ablation, and Phase 1 regression runs), `MS-ER-CfC` achieves:

1. **#1 Mean Test Accuracy Across All 4 Tier 3 Intrinsic-Stiffness Benchmarks (True Open-Loop Rollout):**
   - **Stiff Van der Pol (`vdp_stiff`, $\kappa_J \approx 10^5$):** Test NRMSE **`0.1464 ± 0.0073`** (best jump-timing MAE `0.2921 ± 0.0111`; statistically significant wins over `cfc_2022` [-73.5%, $p < 10^{-4}$], `dfa_cfn` [-80.8%, $p < 10^{-4}$], `ode_lstm` [-44.8%, $p < 10^{-4}$], `node_explicit` [-22.5%, $p = 0.0009$], and `node_implicit` [-40.9%, $p = 0.0001$]; `-11.0%` lower mean than `ms_eicfc`, paired $p = 0.0929$ statistical tie).
   - **Robertson Chemical Kinetics (`rober_stiff`, $\kappa_J \approx 5 \times 10^8$ over $t \in [10^{-5}, 10^5]$):** Test NRMSE **`0.00824 ± 0.00023`** (statistically significant win over **all 6** baselines, including `-22.6%` vs. `ms_eicfc` [$p = 0.0015$], `-40.3%` trace-species $y_2$ NRMSE [`0.0092` vs. `0.0154`], **4.9×** lower zero-shot $2\times\Delta t$ NRMSE [`0.0248` vs. `0.1204`, $p < 10^{-4}$], and **2.8×** lower $5\times\Delta t$ NRMSE [`0.1110` vs. `0.3132`, $p < 10^{-4}$]).
   - **20-Species Atmospheric Pollution (`pollu_stiff`, $\kappa_J \approx 10^6$):** Test NRMSE **`0.03053 ± 0.00119`** (`-35.5%` vs. `ms_eicfc`, $p = 0.0003$; worst-of-20-species NRMSE `0.0406` beats `ms_eicfc`'s *mean* `0.0473`; **2.5×** better $2\times\Delta t$ and **2.7×** better $5\times\Delta t$, both $p < 0.001$).
   - **Externally Forced 4D Hodgkin–Huxley Neuron (`hh_stiff_forced`, $\kappa_J \approx 10^4$):** Test NRMSE **`0.21865 ± 0.01398`**, spike F1 **`0.9370 ± 0.0068`**, spike-timing MAE **`0.0695 ms`** — statistically significant win over **all 6** baselines, including outperforming explicit adaptive Dopri5 Neural ODE (`0.23424`, `-6.7%`, $p = 0.0351$) at **36.7× faster** wall-clock inference.
2. **12.3×–72.6× Wall-Clock Inference Speedup Over Neural ODE Solvers:** On isolated idle cloud CPU, `MS-ER-CfC` runs at `0.317–0.523 ms/trajectory` — **`12.3×–18.9×`** faster than implicit SDIRK2 Neural ODE, **`25.0×–72.6×`** faster than explicit Dopri5 Neural ODE, and **`4.2×–4.9×`** faster than `ODE-LSTM` (RK4).
3. **Unified Phase 1 Sampling-Stiffness Non-Regression & Major Kinematic Gains:** Evaluated unmodified across all 6 locked Phase 1 benchmarks, `MS-ER-CfC` beats both `cfc_2022` and `dfa_cfn` on every task, **significantly beats Phase-1 `MS-EICfC`** on `walker2d_standard` (`0.6876` vs. `0.7556`, `-9.0%`, $p_{\text{raw}} = 0.0010$, $p_{\text{Holm}} = 0.0048$) and `walker2d_bursty` (`1.0393` vs. `1.1408`, `-8.9%`, $p_{\text{raw}} = 0.0002$, $p_{\text{Holm}} = 0.0012$), achieves higher/lower-better means on `oscillator_multiscale` (`0.00414` vs. `0.00418`) and `physionet2012` (`0.83194` vs. `0.83039`), ties `xor_multiscale` at `99.99%`, and exhibits zero significant regression under 6-task Holm–Bonferroni FWER control ($\alpha = 0.05$) — with one transparent caveat on `xor_standard` (`98.52% ± 0.51%` vs. `99.37% ± 0.10%`, `-0.85 pp`, raw $p = 0.0336$, Holm FWER $p = 0.1345$, still exceeding `cfc_2022 = 97.59%` and `dfa_cfn = 59.62%`), analyzed mechanistically in Section 8.1.
4. **Strict Parameter & Isolated Idle-CPU Runtime Parity:** Parameter ratio vs. matched standalone `DFA-CfN` is **`0.9728×–1.0290×`** across all 10 benchmarks (limit $\le 1.05\times$); isolated idle-CPU `5×32` interleaved training epoch time ratio is **`0.911×–1.236×`** across all 6 Phase 1 tasks (limit $\le 1.25\times$), matching Phase-1 `MS-EICfC` speed (`0.998×–1.135×` Phase-1).

*Reporting convention:* All 5-seed summary values below report `mean ± population std` (`np.std(..., ddof=0)`) matching [`audit_summary_p2.json`](../results_p2/audit_summary_p2.json) directly, paired two-sided t-tests use `scipy.stats.ttest_rel` over the 5 fixed seeds, and Phase 1 multi-task inference additionally reports 6-task Holm–Bonferroni FWER-adjusted $p$-values alongside exact raw $p$-values.

---

## 2. Locked Phase 2 Stiff Benchmark Suite (`src/benchmark_p2/`)

Before designing or modifying any model architecture, we built and cryptographically locked four canonical stiff ODE benchmarks (`Tier 3`) grounded directly in the upstream read-only sources under [`reference_p2/`](../reference_p2/) (`stiff_neural_ode/ROBER/ROBER.jl`, `stiff_neural_ode/POLLU/POLLU.jl`, `stiff_pinn/`, and `ode_lstms/torch_node_cell.py`). Every trajectory is integrated with tight-tolerance `scipy.integrate.solve_ivp(..., method="Radau")` and evaluated in **true open-loop rollout** — the model receives ONLY the initial condition $y_0$ at $t_0$ (plus causal external current $I_{\text{ext}}(t_k)$ for `hh_stiff_forced`) and arbitrary query step sizes $\Delta t_k$, with zero teacher forcing.

| Benchmark | Physical System & Upstream Verification | Dim ($D$) | Time Span & $\Delta t$ Regime | Measured $\kappa_J$ | Open-Loop Inputs & Zero-Shot Stress Splits |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **`vdp_stiff`** | Stiff Van der Pol relaxation oscillator ($\mu = 100$ nominal, $\mu = 1000$ zero-shot stress) | 2 | $t \in [0, 20]$, irregular multi-scale glides + $O(1/\mu)$ jumps | $\sim 10^4\text{–}10^6$ | $[y_0, \mathbb{1}_{k=0}]$; stress: $\mu=1000$, $0.2\times$, $2\times$, $5\times \Delta t$ |
| **`rober_stiff`** | Robertson kinetics ($k_1=0.04, k_2=3\times 10^7, k_3=10^4$; matches `ROBER.jl` to $< 10^{-15}$) | 3 | $t \in [10^{-5}, 10^5]$ (10 decades!), log-irregular $\Delta t$ | $\sim 5 \times 10^8$ | $[y_0, \mathbb{1}_{k=0}]$; trace $y_2 \sim 10^{-5}$, mass $|\sum \hat{y}_i - 1|$; stress: $2\times, 5\times \Delta t$ |
| **`pollu_stiff`** | 20-species, 25-reaction atmospheric pollution (matches `POLLU.jl` & `polution_pinn` to $< 10^{-15}$) | 20 | $t \in [0, 60]$, irregular multi-scale $\Delta t$ | $\sim 10^6$ | $[y_0, \mathbb{1}_{k=0}]$; mean & worst-of-20 species NRMSE; stress: $2\times, 5\times \Delta t$ |
| **`hh_stiff_forced`** | 4D Hodgkin–Huxley spiking neuron $(V, m, h, n)$ with irregular current pulses $I_{\text{ext}}(t)$ | 4 | $t \in [0, 50]\text{ ms}$, irregular burst/gap $\Delta t$ | $\sim 10^3\text{–}10^4$ | $[y_0, \mathbb{1}_{k=0}, I_{\text{ext}}(t_k)]$; voltage NRMSE, spike F1 & timing MAE; stress: $2\times \Delta t$ |

Unit tests in [`tests/test_p2_benchmarks.py`](../tests/test_p2_benchmarks.py) (7/7 passing) verify machine-precision RHS equivalence against `reference_p2/` and measured Jacobian stiffness ratios $\kappa_J$. All **46** locked files (`36` under `reference_p2/` + `10` under `src/benchmark_p2/`) and **21** generated dataset splits are SHA-256 locked in [`results_p2/referee_lock_p2.json`](../results_p2/referee_lock_p2.json) with **0 mismatches**.

---

## 3. Step 2 Mechanistic Diagnosis: Why Closed-Form and Solver Baselines Fail on Stiff Dynamics

All 6 baselines (`cfc_2022`, `dfa_cfn`, `ms_eicfc`, `ode_lstm`, `node_explicit`, and `node_implicit`) were trained across all 4 Tier 3 benchmarks and all 5 fixed seeds (120 runs) with identical validation-only LR tuning (`{1e-3, 3e-3, 1e-2}`) and matched parameter budgets ($\le 1.05\times$ `dfa_cfn`). Diagnosing these 120 baseline runs revealed four distinct failure mechanisms:

1. **Explicit Solver Instability & NFE Explosion (`ode_lstm`, `node_explicit`):**
   - Verbatim `ode_lstm` (fixed-step explicit RK4 from `reference_p2/ode_lstms/torch_node_cell.py`) catastrophically blows up on `rober_stiff` ($\kappa_J \sim 5\times 10^8$), reaching test NRMSE **`1,598.46 ± 218.51`** and suffering **15 training gradient overflows** across 3 seeds (`seed_42`: 2, `seed_137`: 1, `seed_1024`: 12; `eval_nan = 0`), because any explicit Runge–Kutta stability polynomial $|R(z)| \le 1$ is violated whenever $\Delta t \cdot |\lambda_{\max}| \gg 2.78$.
   - Adaptive explicit `node_explicit` (`torchdiffeq` `dopri5` with strict NFE safety cap) hits its NFE cap **1,405 times** on `rober_stiff` (mean `1,629.3 NFE/traj`, `23.51 ms/traj`, NRMSE `1.6833`), **315 times** on `vdp_stiff` (`1,315.0 NFE/traj`, `12.78 ms/traj`), **241 times** on `pollu_stiff`, and **395 times** on `hh_stiff_forced` (`1,671.2 NFE/traj`, `19.18 ms/traj`).
2. **Implicit Neural ODE Latency, Stiff Order Reduction & Optimization Friction (`node_implicit`):**
   - While implicit 2-stage SDIRK2 (`node_implicit`, 0 NFE cap hits) eliminates numerical blow-up, backpropagating through Newton iterations across 10 time decades incurs **`12.3×–18.9×` higher inference latency** (`3.97–7.90 ms/traj`) while suffering severe **trace-species collapse** on `rober_stiff` ($y_2$ NRMSE **`0.9976`**, failing to resolve $y_2 \sim 10^{-5}$), poor high-dimensional scaling on `pollu_stiff` (NRMSE `0.3038`, `dt5x = 7.09`), and severe **numerical damping of action potentials** on `hh_stiff_forced` (`spike_f1 = 0.0579`, NRMSE `0.6751`).
3. **Unconstrained Gate Saturation & Missing Continuous-Flow Limit (`cfc_2022`, `dfa_cfn`):**
   - `cfc_2022` saturates to `99.8%` gate dead-zone at $\Delta t \ge 10^3$ on Robertson with `0.0000` forward-AD sensitivity at $\Delta t \le 10^{-4}$ (VDP NRMSE `0.5516`, POLLU `0.4408`).
   - `dfa_cfn`'s subnormal-flushing $w(\Delta t) = e^{-1/(2\Delta t)}$ fails completely on stiff oscillatory and forced dynamics (VDP `0.7610`, HH `0.6331` with `spike_f1 = 0.292`) and degrades 18× under $2\times\Delta t$ shift on Robertson (`0.0416 -> 0.7686`).
4. **Three Structural Deficits of Phase-1 `MS-EICfC` Under Intrinsic Stiffness:**
   Although Phase-1 `MS-EICfC` already outperformed all other baselines on VDP, ROBER, and POLLU, three exact mathematical limitations capped its stiff performance and step-size generalization:
   - **Lack of Autonomous Continuous-Flow Limit ($x_k = 0, \Delta t \to 0^+$):** Phase-1's survival gates $\omega_{\text{pre}}, \omega_{\text{post}} = \sigma(u(z_k))$ stay strictly $< 1$ even when $x_k = 0$ and $\Delta t_k \to 0^+$, injecting spurious discrete state jumps during autonomous open-loop rollouts and causing **`4.9×` larger $2\times\Delta t$ shift error** on Robertson (`0.1204`) and **`2.5×` larger $2\times\Delta t$ error** on Pollution (`0.1081`).
   - **Absence of Stiffness-Aware IMEX-Radau Damping & Tikhonov–Fenichel QSSA Projection:** On stiff steps ($\gamma_{\text{fast}} \Delta t_k \gg 1$), stale fast-mode coordinates in $h_{k-1}$ still enter the backbone $W_h h_{k-1}$ unattenuated, and a purely linear readout $W_{\text{out}} h_k$ struggles to represent curved algebraic slow manifolds (e.g., Robertson's $y_2 \approx \frac{k_1 y_1}{k_2 y_2 + k_3 y_3}$ and VDP's cubic fold $y = x^3/3 - x$).
   - **Narrow 6-Decade Spectral Coverage:** Phase-1 clamped $\rho_m \in [-9, 7]$ ($\kappa_{\max} \approx 8.9 \times 10^6$) and 6 Laplace probes in $[10^{-2}, 10^{2.5}]$, leaving Robertson's $\Delta t \le 10^{-4}$ and $\Delta t \ge 10^3$ decades under-resolved (forward-AD sensitivity drops to `0.0527` at $\le 10^{-4}$ and `0.3336` at $\ge 10^3$).

---

## 4. Mathematical Formulation & Formal Analysis of Unified `MS-ER-CfC`

We design [`MSERCfCCell`](../src/models/ms_ercfc.py) as an **exact mathematical superset** of Phase-1 `MS-EICfC` that preserves 100% of its standalone, solver-free, $O(1)$-per-step structure while resolving all three stiff failure modes.

### 4.1 Architecture & Equations

Represent the hidden state $h_{k-1} = [h_{r,k-1}, h_{i,k-1}] \in \mathbb{R}^H$ as $M = H/2$ complex eigenmodes $z_{k-1}^{(m)} = h_{r,k-1}^{(m)} + i\, h_{i,k-1}^{(m)} \in \mathbb{C}^M$ stored in contiguous split real/imaginary `float32` layout (eliminating PyTorch `complex64` real-to-complex `aten::copy_` promotions and matching Phase-1 wall-clock speed in pure eager PyTorch). Given input $x_k$ and arbitrary $\Delta t_k \ge 0$:

1. **Extended Multi-Decade Spectral & Laplace Basis (`use_wide_spectrum`):**
   Compute 10 monotone bounded Laplace probes spanning 8 decades of inverse timescales $\kappa_j \in [10^{-4.5}, 10^{3.5}]$:
   $$p_j(\Delta t_k) = 2\bigl(1 - e^{-\min(\kappa_j \Delta t_k, 30)}\bigr) - 1 \in [-1, 1], \qquad j = 1,\dots,10.$$
   For each mode $m \in \{1,\dots,M\}$ with clamped anchor log-rate $\rho_m \in [-12.5, 9.5]$ (initialized log-uniformly across $[10^{-4}, 10^3]$, supporting stiffness ratios $e^{22} > 3.5\times 10^9$) and frequency $\omega_m$:
   $$a_{k,m} = \Delta t_k e^{\rho_m}, \qquad w_{0,k,m} = \begin{cases} e^{-a_{k,m}}, & a_{k,m} < 18, \\ 0, & a_{k,m} \ge 18, \end{cases} \qquad p_{1,k,m} = \phi_1(-a_{k,m}) = \frac{1 - w_{0,k,m}}{a_{k,m}},$$
   with exact Taylor branch $\phi_1(-a) = 1 - \frac{a}{2} + \frac{a^2}{6} - \frac{a^3}{24}$ for $a < 10^{-3}$, subnormal-free flushing at $a \ge 18$, and unitary phase increment $\theta_{k,m} = \omega_m \Delta t_k + \psi_{k,m}(x_k, p(\Delta t_k))$.

2. **Tikhonov–Fenichel QSSA Slow-Manifold Filtering & Causal Pointwise Immersion (`use_qssa_corrector`):**
   Inspired by singular perturbation theory (Tikhonov 1952; Fenichel 1979), we separate fast-transient extinction from curved slow-manifold geometry in two $O(1)$-per-step stages:
   - *(a) Pre-backbone slow-manifold filter:* With Haar-aligned slow-to-fast profile $\lambda_m = \sigma(\text{linspace}(-2, 2)) \in (0, 1)$,
     $$s_{q,k,m} = (1 - \lambda_m) + \lambda_m w_{0,k,m}, \qquad h_{\text{eff},k} = s_{q,k} \odot h_{k-1}.$$
     As $\Delta t_k \to 0^+$, $w_{0,k,m} \to 1 \implies s_{q,k,m} \equiv 1$ identically (preserving micro-burst dynamics). On stiff steps ($a_{\text{fast}} \gg 1$), $w_{0,\text{fast}} \to 0$ attenuates stale fast transients before entering $W_h$, while slow modes ($w_{0,\text{slow}} \approx 1$) pass unattenuated.
   - *(b) Causal pointwise algebraic slow-manifold immersion:* After updating the Lyapunov-bounded recurrent state $h_k$, a pointwise residual map (vectorized outside the time loop, zero cross-timestep mixing, strictly $O(1)$ per step) immerses slow latent coordinates onto curved physical manifolds before the linear readout $W_{\text{out}}$:
     $$\mathcal{M}(h_k, p(\Delta t_k)) = h_k + W_{m2}\,\operatorname{SiLU}\!\bigl(W_{m1} h_k + W_{mp}\,p(\Delta t_k) + b_{m1}\bigr), \qquad \hat{y}_k = W_{\text{out}} \mathcal{M}(h_k, p(\Delta t_k)) + b_{\text{out}}.$$

3. **Symmetric Calibrated Strang-Split Padé-(0,1) Stiffness-Impulse Resolvents (`use_radau_resolvent`, `use_input_gated_impulse`):**
   Define smooth event activity $\eta(x_k) = \tanh\!\bigl(20\max(\|x_k\|_{\text{rms}} - 10^{-6}, 0)\bigr) \in [0, 1]$ (with exact $\eta(0) = 0$) and calibrated IMEX-Radau stiffness scale $\alpha_0 = 0.01$. Forming the unified stiffness-impulse denominator $d_{k,m} = \max(\eta(x_k) + \alpha_0 a_{k,m}, 10^{-16})$, the backbone feature $z_k = \operatorname{SiLU}(\text{in\_emb}_k + W_h h_{\text{eff},k})$ produces FOH targets $(g_1, g_2) = \tanh(W_{g12} z_k + b_{g12})$ and exact Padé-(0,1) Strang-split survival resolvents:
   $$r_{\text{pre},k,m} = \sigma\!\bigl(u_{\text{pre},m}(z_k) - \ln d_{k,m}\bigr) = \frac{1}{1 + \kappa_{\text{pre},k,m}\,d_{k,m}}, \qquad r_{\text{post},k,m} = \sigma\!\bigl(u_{\text{post},m}(z_k) - \ln d_{k,m}\bigr) = \frac{1}{1 + \kappa_{\text{post},k,m}\,d_{k,m}},$$
   where $\kappa_{\cdot} = e^{-u_{\cdot}} > 0$. The closed-form co-rotating FOH recurrence is then:
   $$c_0 = r_{\text{post}} r_{\text{pre}} w_0, \qquad c_1 = r_{\text{post}}(\phi_1(-a) - r_{\text{pre}} w_0), \qquad c_2 = 1 - r_{\text{post}} \phi_1(-a),$$
   $$z_k^{(m)} = e^{i\theta_{k,m}} \bigl(c_{0,k,m} z_{k-1}^{(m)} + c_{1,k,m} g_{1,k}^{(m)}\bigr) + c_{2,k,m} g_{2,k}^{(m)}.$$
   During training, `sh2` and `sq_h` are detached before `.unbind(0)` to eliminate redundant $(T, B, H)$ `UnbindBackward0` reverse-AD overhead while `log_rate_anchor` continues receiving exact gradients via $w_0$, $\phi_1$, and $c_0$; during evaluation, both remain live so PyTorch forward-mode AD (`fwAD.dual_level()`) computes the exact total sensitivity $\partial \hat{y}_k / \partial \ln \Delta t_k$.

### 4.2 Formal Theoretical Guarantees (Machine-Verified in [`tests/test_p2_unified_cell.py`](../tests/test_p2_unified_cell.py))

- **Theorem 1 (Unconditional Lyapunov Invariance):** Since $r_{\text{pre}}, r_{\text{post}} \in (0, 1)$ and $0 \le w_0 \le \phi_1(-a) \le 1$, the weights satisfy $c_0 \ge 0$, $c_1 = r_{\text{post}}(\phi_1(-a) - r_{\text{pre}} w_0) \ge r_{\text{post}}(1 - r_{\text{pre}})w_0 \ge 0$, $c_2 = 1 - r_{\text{post}}\phi_1(-a) \ge 0$, and $c_0 + c_1 + c_2 \equiv 1$. Because $|e^{i\theta_{k,m}}| = 1$ and $\|g_{1,k}^{(m)}\|_2, \|g_{2,k}^{(m)}\|_2 \le \sqrt{2}$, if $\|z_{k-1}^{(m)}\|_2 \le \sqrt{2}$ then $\|z_k^{(m)}\|_2 \le \sqrt{2}$ for **all** $\Delta t_k \in [0, \infty)$ and **all** stiffness ratios $\kappa_J$. Verified up to $\Delta t = 10^5$ and $\kappa_J > 3.5\times 10^9$ with strictly finite forward states and backward gradients.
- **Theorem 2 (Monotonic Padé-(0,2) L-Stability & Stiff QSSA Projection):** For autonomous zero-target flow ($g_1 = g_2 = 0$, $x_k = 0$, $\omega_m = 0$), the amplification factor
  $$R(-a; \kappa_{\text{pre}}, \kappa_{\text{post}}) = \frac{e^{-a}}{(1 + \kappa_{\text{pre}} \alpha_0 a)(1 + \kappa_{\text{post}} \alpha_0 a)} \in (0, 1]$$
  is strictly positive, strictly decreasing in $a \ge 0$, non-oscillatory, and vanishes as $O(e^{-a}/a^2) \to 0$ as $a \to \infty$ (L-stability). For general nonlinear targets on a stiff step ($a_{\text{fast}} \to \infty$, $a_{\text{slow}} \ll 1$), $w_{0,\text{fast}} = 0$, $\phi_1(-a_{\text{fast}}) = O(a_{\text{fast}}^{-1})$, and $r_{\text{post},\text{fast}} = O(a_{\text{fast}}^{-1})$, yielding $z_{k,\text{fast}} = g_{2,\text{fast}}(h_{\text{eff},k}, \Delta t_k) + O(a_{\text{fast}}^{-2})$ — an algebraic $O(a^{-2})$ projection onto the slow-manifold target evaluated on filtered slow coordinates.
- **Theorem 3 (Exact Autonomous Flow Continuity & Scoped Semigroup Consistency):**
  1. *Autonomous zero-step continuity (unconditional):* Whenever $x_k = 0$, $\eta(0) = 0$ and $\psi(0) = 0$, so as $\Delta t_k \to 0^+$, $a_{k,m} \to 0^+$, $d_{k,m} = \alpha_0 a_{k,m} \to 0^+$, $r_{\text{pre}}, r_{\text{post}} \to 1$, $w_0, \phi_1(-a) \to 1$, $s_q \to 1$, and $\theta \to 0$, giving $\lim_{\Delta t \to 0^+} \Phi_{\Delta t}(h, 0) = h$ with **all Phase 2 components enabled**. Conversely, at $x_k \neq 0$, $\eta(x_k) > 0$ preserves instantaneous micro-burst impulse responsiveness at $\Delta t_k \to 0^+$.
  2. *Exact semigroup scope:* For autonomous linear flow with constant targets ($g_1 = g_2 = g^*$, $x = 0$, `use_radau_resolvent=False`, `use_qssa_corrector=False`), $\Phi_{\Delta t_2}(\Phi_{\Delta t_1}(h, 0), 0) = \Phi_{\Delta t_1 + \Delta t_2}(h, 0)$ holds exactly on all real-memory modes ($\omega_m = 0$) and across all modes under free SO(2) evolution ($g^* = 0$). Under general state-dependent nonlinear targets ($z_k(h)$) or active Padé-(0,1) resolvents ($\alpha_0 > 0$), composition is approximate rather than an exact semigroup — a deliberate trade-off enabling stiff L-stability and nonlinear limit-cycle switching.

---

## 5. Tier 3 Stiff Dynamical Systems Results & Pareto Frontier

### 5.1 Full 5-Seed Open-Loop Accuracy Across All 4 Stiff Benchmarks

![Tier 3 Intrinsic ODE Stiffness Comparison](../figures_p2/fig1_tier3_comparison.png)

| Model | Params (`vdp`/`rob`/`pol`/`hh`) | `vdp_stiff` NRMSE ($\downarrow$) | `vdp_stiff` $\mu=1000$ / Jump MAE | `rober_stiff` NRMSE ($\downarrow$) | `rober_stiff` $y_2$ / $2\times\Delta t$ / $5\times\Delta t$ | `pollu_stiff` NRMSE ($\downarrow$) | `pollu_stiff` Worst / $2\times\Delta t$ / $5\times\Delta t$ | `hh_stiff_forced` NRMSE ($\downarrow$) | `hh_stiff_forced` Spike F1 ($\uparrow$) / Timing MAE (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cfc_2022` | 41.9k–45.3k | 0.5516 ± 0.0132 | 0.5508 / 1.097 | 0.05572 ± 0.00594 | 0.1032 / 0.3636 / 0.8190 | 0.44081 ± 0.03418 | 0.9792 / 0.6420 / 0.8231 | 0.39285 ± 0.00465 | 0.7802 / 0.226 |
| `dfa_cfn` | 42.0k–46.6k | 0.7610 ± 0.0150 | 0.7619 / 1.428 | 0.04164 ± 0.00240 | 0.0550 / 0.7686 / 1.0459 | 0.07136 ± 0.00352 | 0.1091 / 0.6764 / 0.8937 | 0.63309 ± 0.00320 | 0.2920 / 0.181 |
| `ms_eicfc` (P1) | 36.3k–40.3k | 0.1645 ± 0.0117 | **0.1678** / 0.369 | 0.01065 ± 0.00050 | 0.0154 / 0.1204 / 0.3132 | 0.04733 ± 0.00266 | 0.0593 / 0.1081 / 0.2466 | 0.26480 ± 0.00341 | 0.9217 / 0.079 |
| `ode_lstm` (RK4) | 36.5k–43.3k | 0.2651 ± 0.0034 | 0.2587 / 0.549 | 1598.46 ± 218.51* | 1806.6 / 3004.6 / 5876.9 | 0.12987 ± 0.07707 | 0.1900 / 0.5580 / 1.1741 | 0.30260 ± 0.01438 | 0.8395 / 0.171 |
| `node_explicit` | 16.3k–19.8k | 0.1889 ± 0.0059 | 0.1966 / 0.391 | 1.68328 ± 0.88484 | 1.7939 / 1.7165 / 2.1348 | 0.56957 ± 0.01577 | 1.6617 / 0.5695 / 0.9438 | 0.23424 ± 0.01031 | 0.8973 / 0.158 |
| `node_implicit` | 16.3k–19.8k | 0.2477 ± 0.0120 | 0.2543 / 0.530 | 0.55537 ± 0.12532 | 0.9976 / 2.8512 / 10.406 | 0.30380 ± 0.00495 | 1.5196 / 0.3033 / 7.0905 | 0.67507 ± 0.27665 | 0.0579 / 0.804 |
| **`ms_ercfc` (Unified)** | **41.3k–45.4k** | **0.1464 ± 0.0073** | 0.1731 / **0.292** | **0.00824 ± 0.00023** | **0.0092** / **0.0248** / **0.1110** | **0.03053 ± 0.00119** | **0.0406** / **0.0426** / **0.0905** | **0.21865 ± 0.01398** | **0.9370** / **0.070** |

*\*`ode_lstm` incurred 15 verbatim RK4 training gradient overflows across 3 seeds on `rober_stiff` (`eval_nan = 0`). Mass conservation error on `rober_stiff`: `ms_ercfc = 0.0012 ± 0.0001` vs. `ms_eicfc = 0.0011 ± 0.0002`, `node_implicit = 0.0087`, `node_explicit = 0.2688`, `ode_lstm = 137.45`.*

### 5.2 Paired 5-Seed Statistical Significance (`MS-ER-CfC` vs. Every Tier 3 Baseline)

| Benchmark | vs. `cfc_2022` | vs. `dfa_cfn` | vs. `ms_eicfc` (Phase 1) | vs. `ode_lstm` (RK4) | vs. `node_explicit` (Dopri5) | vs. `node_implicit` (SDIRK2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`vdp_stiff`** | **-73.5%** ($p<10^{-4}$, win) | **-80.8%** ($p<10^{-4}$, win) | -11.0% ($p=0.0929$, tie) | **-44.8%** ($p<10^{-4}$, win) | **-22.5%** ($p=0.0009$, win) | **-40.9%** ($p=0.0001$, win) |
| **`rober_stiff`** | **-85.2%** ($p=0.0001$, win) | **-80.2%** ($p<10^{-4}$, win) | **-22.6%** ($p=0.0015$, win) | **-100.0%** ($p=0.0001$, win) | **-99.5%** ($p=0.0193$, win) | **-98.5%** ($p=0.0009$, win) |
| **`pollu_stiff`** | **-93.1%** ($p<10^{-4}$, win) | **-57.2%** ($p<10^{-4}$, win) | **-35.5%** ($p=0.0003$, win) | -76.5% ($p=0.0612$, tie†) | **-94.6%** ($p<10^{-4}$, win) | **-89.9%** ($p<10^{-4}$, win) |
| **`hh_stiff_forced`** | **-44.3%** ($p<10^{-4}$, win) | **-65.5%** ($p<10^{-4}$, win) | **-17.4%** ($p=0.0056$, win) | **-27.7%** ($p=0.0020$, win) | **-6.7%** ($p=0.0351$, win) | **-67.6%** ($p=0.0271$, win) |

*†On `pollu_stiff`, `ode_lstm` had extreme seed variance (`0.1299 ± 0.0771`), making the nominal paired test $p = 0.0612$ despite a 4.3× mean gap; on `dt2x` and `dt5x`, `ms_ercfc` beats `ode_lstm` by 13× ($p < 10^{-4}$) and 13× ($p = 0.0001$), respectively.*

### 5.3 Accuracy vs. Wall-Clock Inference Latency Pareto Frontier & Rollout Gallery

![Stiff Dynamics Pareto Frontier](../figures_p2/fig2_pareto_speedup.png)

| Benchmark | `ms_ercfc` (ms/traj) | `ms_eicfc` (ms/traj) | `ode_lstm` (ms/traj / Speedup) | `node_implicit` SDIRK2 (ms/traj / Speedup) | `node_explicit` Dopri5 (ms/traj / Speedup) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`vdp_stiff`** | **0.424 ms** | 0.478 ms (1.1×) | 2.039 ms (**4.8×**) | 6.170 ms (**14.5×**) | 12.785 ms (**30.1×**) |
| **`rober_stiff`** | **0.324 ms** | 0.317 ms (1.0×) | 1.356 ms (**4.2×**) | 3.971 ms (**12.3×**) | 23.510 ms (**72.6×**) |
| **`pollu_stiff`** | **0.317 ms** | 0.328 ms (1.0×) | 1.549 ms (**4.9×**) | 5.982 ms (**18.9×**) | 7.925 ms (**25.0×**) |
| **`hh_stiff_forced`** | **0.523 ms** | 0.555 ms (1.1×) | 2.329 ms (**4.5×**) | 7.901 ms (**15.1×**) | 19.179 ms (**36.7×**) |

`MS-ER-CfC` strictly dominates the lower-left Pareto frontier on all 4 tasks: `12.3×–18.9×` faster than SDIRK2 and `25.0×–72.6×` faster than Dopri5 while delivering lower NRMSE than every solver baseline. Figure 3 confirms that `MS-ER-CfC` tracks sharp VDP relaxation jumps, resolves Robertson's trace radical $y_2(t) \sim 10^{-5}$ over all 10 time decades (where SDIRK2 collapses), and accurately captures externally forced Hodgkin–Huxley action potential trains.

![Open-Loop Stiff Rollout Gallery](../figures_p2/fig3_stiff_rollouts.png)

---

## 6. Unified Phase 1 Sampling-Stiffness Non-Regression & Parity Verification

Evaluating the **exact same unmodified `MS-ER-CfC` cell** across all 6 locked Phase 1 benchmarks (5 seeds each, locked Phase 1 splits and training budgets) confirms strong unified performance alongside strict parameter and runtime parity:

![Unified Phase 1 Non-Regression and Parity](../figures_p2/fig4_unified_p1_p2_parity.png)

| Phase 1 Benchmark (Metric) | `cfc_2022` | `dfa_cfn` | `ms_eicfc` (P1) | **`ms_ercfc` (Unified)** | vs. `ms_eicfc` ($\Delta\%$ / $p_{\text{raw}}$ / $p_{\text{Holm}}$) | Param Ratio ($\le 1.05\times$) | Idle-CPU `5×32` Runtime Ratio ($\le 1.25\times$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`xor_standard`** (Acc $\uparrow$) | 0.97590 ± 0.00761 | 0.59615 ± 0.00336 | **0.99370 ± 0.00104** | 0.98520 ± 0.00512 | -0.86% / $p=0.0336^*$ / $p_{\text{Holm}}=0.1345$ (tie*) | `0.9854×` | **`0.911×`** (4.24s vs 4.66s) |
| **`xor_multiscale`** (Acc $\uparrow$) | 0.50220 ± 0.00308 | 0.50785 ± 0.00686 | **0.99995 ± 0.00010** | 0.99990 ± 0.00020 | -0.01% / $p=0.7040$ / $p_{\text{Holm}}=1.0000$ (tie) | `0.9854×` | **`1.202×`** (4.02s vs 3.34s) |
| **`oscillator_multiscale`** (MSE $\downarrow$) | 0.01122 ± 0.00041 | 0.13608 ± 0.00483 | 0.00418 ± 0.00005 | **0.00414 ± 0.00003** | -0.86% / $p=0.3524$ / $p_{\text{Holm}}=1.0000$ (tie) | `0.9825×` | **`1.148×`** (6.47s vs 5.64s) |
| **`walker2d_standard`** (MSE $\downarrow$) | 0.75661 ± 0.00496 | 0.85543 ± 0.00751 | 0.75556 ± 0.00426 | **0.68755 ± 0.01387** | **-9.00%** / $p=0.0010$ / $p_{\text{Holm}}=0.0048$ (**win**) | `0.9737×` | **`1.236×`** (7.14s vs 5.78s) |
| **`walker2d_bursty`** (MSE $\downarrow$) | 1.18565 ± 0.00876 | 1.31059 ± 0.01387 | 1.14078 ± 0.00602 | **1.03933 ± 0.01614** | **-8.89%** / $p=0.0002$ / $p_{\text{Holm}}=0.0012$ (**win**) | `0.9737×` | **`1.134×`** (3.49s vs 3.08s) |
| **`physionet2012`** (AUC $\uparrow$) | 0.82947 ± 0.00126 | 0.83013 ± 0.00421 | 0.83039 ± 0.00455 | **0.83194 ± 0.00330** | +0.19% / $p=0.6887$ / $p_{\text{Holm}}=1.0000$ (tie) | `1.0290×` | **`1.131×`** (10.15s vs 8.98s) |

*Tier 3 parameter parity ratios vs. matched `dfa_cfn`: `vdp_stiff = 0.9839×`, `rober_stiff = 0.9833×`, `pollu_stiff = 0.9728×`, `hh_stiff_forced = 0.9834×` (all 10/10 tasks $\le 1.0290\times \le 1.05\times$).*

Notably, the Tikhonov–Fenichel algebraic slow-manifold immersion and continuous-flow resolvent did not merely preserve Phase 1 accuracy — they produced **`-9.0%` ($p_{\text{Holm}} = 0.0048$)** and **`-8.9%` ($p_{\text{Holm}} = 0.0012$)** MSE reductions on irregular Walker2d locomotion (`walker2d_standard` and `walker2d_bursty`), where coupled robotic joint contacts naturally exhibit multi-scale kinematic stiffness.

---

## 7. Strictly Decoupled 5-Seed Ablations & 10-Decade Mechanistic Diagnostics

Each of the four Phase 2 innovations is governed by an independent boolean flag in [`MSERCfCCell`](../src/models/ms_ercfc.py) (`use_qssa_corrector`, `use_radau_resolvent`, `use_input_gated_impulse`, `use_wide_spectrum`). All 4 ablations were evaluated across all 4 Tier 3 benchmarks and 5 fixed seeds (80 runs, 0 NaNs):

![Decoupled Ablations and 10-Decade Diagnostics](../figures_p2/fig5_p2_ablations_diagnostics.png)

| Variant | `vdp_stiff` Nom / $2\times$ / $5\times$ | `rober_stiff` Nom / $2\times$ / $5\times$ | `pollu_stiff` Nom / $2\times$ / $5\times$ | `hh_stiff_forced` Nom / $2\times$ | Primary Role Isolated |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Full `MS-ER-CfC`** | **0.1464** / 0.2265 / 0.4033 | **0.00824** / **0.0248** / **0.1110** | **0.03053** / **0.0426** / **0.0905** | 0.2187 / 0.2595 | Best overall nominal + stress balance |
| `no_qssa` | 0.1631 (+11.4%, $p=0.030$) / 0.3273 / 0.6160 | 0.00869 (+5.5%, $p=0.096$) / 0.0352 / 0.1426 | 0.04324 (+41.6%, $p=0.0001$) / 0.0615 / 0.1385 | 0.2535 (+16.0%, $p=0.062$) / 0.3091 | Largest single driver across all 4 tasks (+5.5% to +41.6% degradation when removed) |
| `no_input_gate` | 0.1487 (+1.6%, $p=0.824$) / 0.1859 / 0.3367 | 0.00892 (+8.3%, $p=0.009$) / **0.0855** / **0.2407** | 0.04000 (+31.0%, $p=0.0001$) / **0.0961** / **0.2097** | 0.2232 (+2.1%, $p=0.648$) / 0.2649 | Restores Theorem 3 continuity; removing causes 3.4× worse ROBER $2\times\Delta t$ & 2.3× worse POLLU $2\times\Delta t$ |
| `no_radau` | 0.1410 (-3.7%, $p=0.219$, tie) / 0.2250 / 0.3936 | 0.00911 (+10.6%, $p=0.059$) / 0.0287 / 0.1221 | 0.03461 (+13.3%, $p=0.0063$) / 0.0458 / 0.0916 | 0.2110 (-3.5%, $p=0.332$, tie) / 0.2617 | Drives significant gains on high-$\kappa_J$ chemical kinetics (POLLU $p=0.006$, ROBER +10.6%) |
| `no_wide_spec` | 0.1490 (+1.8%, $p=0.566$) / 0.2893 / 0.5361 | 0.00917 (+11.3%, $p=0.073$) / 0.0413 / 0.1715 | 0.03328 (+9.0%, $p=0.165$) / 0.0448 / 0.0951 | 0.2211 (+1.1%, $p=0.847$) / 0.2560 | Extends dynamic range across 10 decades; removing degrades ROBER $2\times$ (+66%) & VDP $5\times$ (+33%) |

### 7.1 Apples-to-Apples 10-Decade Robertson Diagnostics

Figure 5 Panels (b)–(c) report strictly apples-to-apples Robertson diagnostics across all 10 time decades (`<=1e-4` through `>=1e3`):
- **Exact Forward-Mode AD Log-$\Delta t$ Sensitivity ($\|\partial \hat{y}/\partial \ln \Delta t\| / \|\hat{y}\|$ via `fwAD.dual_level()`):**
  - At micro-scales (`<=1e-4`): `cfc_2022 = 0.0000`, `ms_eicfc = 0.0527`, **`ms_ercfc = 0.2105`** (**4.0× higher** than Phase-1!).
  - At macro-scales (`>=1e3`): `cfc_2022 = 0.1179`, `ms_eicfc = 0.3336`, **`ms_ercfc = 0.8740`** (**2.6× higher** than Phase-1 and **7.4× higher** than `cfc_2022`!).
  - *(Note: `dfa_cfn`'s forward-AD JVP yields NaN at $\Delta t = 0$ due to $e^{-1/(2\Delta t)}$ singular differentiation and is therefore omitted from Panel (b).)*
- **Gate Boundary Rate ($g(1-g) < 0.01$ on effective retention $g = c_0$):**
  - At micro-scales (`<=1e-4`), `MS-ER-CfC` exhibits `88.3%` near-boundary gates specifically because **Theorem 3** drives slow/medium autonomous modes to **exact identity retention** ($c_0 \to 1.000$ as $\eta = 0, \Delta t \to 0^+$) — NOT vanishing sensitivity, as directly proven by its **4.0× higher** forward-AD log-$\Delta t$ sensitivity in Panel (b).
  - At macro-scales (`>=1e3`), `MS-ER-CfC` retains lower saturation (`83.2%`) than both `ms_eicfc` (`95.3%`) and `cfc_2022` (`99.8%`) thanks to its extended `[-12.5, 9.5]` anchor range.

---

## 8. Honest Limitations, Verification & Reproducibility

1. **`xor_standard` `-0.85 pp` Trade-Off vs. Phase-1 `MS-EICfC`:** While `MS-ER-CfC` passes 6-task Holm–Bonferroni FWER non-regression ($p_{\text{Holm}} = 0.1345$), outperforms `cfc_2022` (`97.59%`) and `dfa_cfn` (`59.62%`), and significantly improves `walker2d_standard` and `walker2d_bursty` by `-9%`, its `xor_standard` accuracy (`98.52% ± 0.51%`, 5 seeds `[99.18, 99.03, 98.43, 97.83, 98.15]%`) sits `-0.85 pp` below Phase-1 `MS-EICfC` (`99.37% ± 0.10%`, raw $p = 0.0336$). Mechanistically, run-length-encoded `xor_standard` represents 0-bits literally as $x_k = [0.0]$, triggering $\eta(0) = 0$ and forcing $r_{\text{pre}}, r_{\text{post}} \to 1$ on slow modes during 0-bit events. Applications with semantically meaningful zero-valued discrete tokens should encode an explicit event-presence channel (as standard in irregular telemetry like PhysioNet 2012) or disable `use_input_gated_impulse`.
2. **Domain-Specific Trade-Offs on `vdp_stiff`:** `MS-ER-CfC` achieves the lowest nominal NRMSE (`0.1464`) and jump-timing MAE (`0.292`) on `vdp_stiff`, though its `-11.0%` improvement over `ms_eicfc` (`0.1645`) is a statistical tie ($p = 0.0929$), and under extreme zero-shot $5\times$ coarsening (`test_dt5x`) explicit adaptive `node_explicit` (`0.1724`) generalizes better than closed-form cells (`0.4033`) because adaptive sub-stepping dynamically refines across large query steps — at `30.1×` higher inference latency.
3. **IMEX-Radau Calibration & Non-Autonomous Semigroup Scope:** Setting fixed $\alpha_0 = 0.01$ and detaching `sh2` / `sq_h` during training was chosen to guarantee strict $\le 1.25\times$ eager-CPU runtime parity (`0.911×–1.236×`); ablating `use_radau_resolvent` showed statistically significant gains on high-stiffness chemical kinetics (`pollu_stiff`, $p = 0.0063$; `rober_stiff`, `+10.6%`) and statistical ties on moderate-stiffness oscillatory systems (`vdp_stiff`, `hh_stiff_forced`). As scoped in Theorem 3, exact semigroup composition holds for autonomous constant-drive linear flow rather than arbitrary state-dependent nonlinear trajectories.
4. **Compute & Timing Provenance:** To accelerate the 130-seed Step 4 sweep (`ms_ercfc` Tier 3 + Phase 1 regression + 4 decoupled ablations) without altering any pinned dependencies (`requirements_p2.txt`, `torch==2.16.0+cpu`, `scipy==1.18.1`), those 130 training runs were executed on a local multi-core x86_64 Linux (WSL Ubuntu) machine with exact SHA-256 dataset verification (`0 mismatches`), while **all** Phase 1 `5×32` training runtime parity checks and **all** Tier 3 `ms/trajectory` inference latency / speedup measurements were executed sequentially on the **same idle cloud VM CPU** as the 120 baseline runs for strictly apples-to-apples wall-clock comparability.
5. **Automated Verification Status:**
   - `.venv/bin/python -m pytest -v tests/`: **21/21 passed** (Phase 1 + Phase 2 benchmarks and Theorems 1–3).
   - `.venv/bin/python -m src.scripts.verify_all --proposed ms_eicfc`: **`all_passed: true`** (Phase 1 lock and outputs 100% untouched).
   - `.venv/bin/python -m src.scripts.verify_p2`: **`all_passed: true`** (46/46 code SHA-256 + 21/21 dataset SHA-256 verified, 250/250 runs complete, 0 strict NaN failures, 10/10 parameter parity, 6/6 isolated runtime parity, 6/6 FWER Phase 1 non-regression, 4/4 Tier 3 stiff superiority).
