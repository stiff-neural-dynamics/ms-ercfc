"""Formal mathematical and architectural unit tests for the unified MS-ER-CfC cell.

Verifies:
1. Parameter parity (<= 1.05x matched DFA-CfN) across ALL 10 benchmarks (6 Phase 1 + 4 Tier 3).
2. Algebraic exactness of the pure-float32 split-[h_r, h_i] Strang-split FOH + Pade-(0,1)
   resolvent step against explicit complex64 evaluation, convex partition of unity
   (c0, c1, c2 >= 0, c0 + c1 + c2 == 1), and exact apples-to-apples gate diagnostics (c0*(1-c0)).
3. Theorem 1: Unconditional Lyapunov boundedness (||z^(m)||_2 = hypot(h_r^(m), h_i^(m)) <= sqrt(2))
   and finite forward/backward gradients across extreme dt in [0, 1e5] and stiffness kappa >= 1e8.
4. Theorem 2: Exact monotonic Pade-(0,2) L-stability
   R(-a; kappa_pre, kappa_post) = exp(-a) / ((1 + kappa_pre*alpha_0*a)*(1 + kappa_post*alpha_0*a)) -> 0
   without oscillation as dt -> inf, plus Tikhonov-Fenichel QSSA slow-manifold filtering & projection
   (z_fast -> g2_fast(h_slow, dt) as a_fast -> inf while fast transients are extinguished in s_q * h).
5. Theorem 3: Exact autonomous flow continuity lim_{dt -> 0+} Phi_dt(h, 0) = h unconditionally
   with ALL Phase 2 components enabled, discrete micro-burst impulse preservation at x != 0,
   and exact linear semigroup composition when resolvents are unity (use_radau=False, use_input_gate=False).
6. Strictly decoupled ablation flags (all 4 orthogonal flags), obs_mask / step_mask handling
   (matching Phase 1 PhysioNet/XOR conventions), and exact PyTorch forward-mode AD (`fwAD.dual_level()`).
"""

import math
import torch
import torch.autograd.forward_ad as fwAD

from src.benchmark.config import BENCHMARK_ORDER, BENCHMARKS, MAX_PARAM_RATIO
from src.benchmark_p2.config import P2_BENCHMARK_ORDER, P2_BENCHMARKS, P2_MAX_PARAM_RATIO
from src.models.dfa_cfn import StandaloneDFACfN
from src.models.ms_ercfc import MSERCfCCell, StandaloneMSERCfC


def _count_params(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def test_ms_ercfc_parameter_parity_all_10_benchmarks():
    """Verify MS-ER-CfC satisfies <= 1.05x DFA-CfN parameter parity on all 6 Phase 1 + 4 Phase 2 benchmarks."""
    for bname in BENCHMARK_ORDER:
        spec = BENCHMARKS[bname]
        p_dfa = _count_params(StandaloneDFACfN(spec))
        p_er = _count_params(StandaloneMSERCfC(spec))
        ratio = p_er / p_dfa
        assert ratio <= MAX_PARAM_RATIO, f"Phase 1 {bname}: ratio={ratio:.4f}x > {MAX_PARAM_RATIO}x"

    for bname in P2_BENCHMARK_ORDER:
        spec = P2_BENCHMARKS[bname]
        p_dfa = _count_params(StandaloneDFACfN(spec))
        p_er = _count_params(StandaloneMSERCfC(spec))
        ratio = p_er / p_dfa
        assert ratio <= P2_MAX_PARAM_RATIO, f"Phase 2 {bname}: ratio={ratio:.4f}x > {P2_MAX_PARAM_RATIO}x"


def test_foh_strang_resolvent_algebraic_identity():
    """Verify split-[h_r, h_i] float32 update == explicit complex64 Strang-split convex FOH to 1e-6."""
    torch.manual_seed(7)
    B, M = 6, 16
    H = 2 * M
    cell = MSERCfCCell(input_size=4, hidden_size=H, backbone_units=32)
    cell.eval()
    x = torch.randn(1, B, 4)
    dt = torch.tensor([[[0.0], [1e-4], [0.1], [1.5], [20.0], [500.0]]])  # (1, B, 1)
    hx = torch.randn(B, H).clamp(-0.9, 0.9)

    with torch.no_grad():
        _, in_emb, w0, p1, cos_th, sin_th, sh2, sq_h = cell.compute_preloop_tensors(x, dt)
        h_fast, g_out, gd_out = cell.step_with_kernels(
            in_emb[0], hx, w0[0], p1[0], cos_th[0], sin_th[0],
            sh2_t=sh2[0], sq_h_t=sq_h[0], return_diag=True,
        )

        # Explicit textbook complex64 Strang-split Pade-(0,1) resolvent evaluation
        h_eff = sq_h[0] * hx
        z = torch.nn.functional.silu(in_emb[0] + torch.nn.functional.linear(h_eff, cell.h_proj.weight))
        g12 = torch.tanh(cell.head_g12(z))

        eta = cell.compute_event_activity(x)[0]  # (B, 1)
        rho = torch.clamp(cell.log_rate_anchor, cell.log_rate_min, cell.log_rate_max)[0]
        a = dt[0] * torch.exp(rho)
        denom = torch.clamp(eta + cell.RADAU_ALPHA * a, min=1e-16)
        u_pre, u_post = cell.head_gates(z).chunk(2, dim=1)
        r_pre = 1.0 / (1.0 + torch.exp(-u_pre) * denom)
        r_post = 1.0 / (1.0 + torch.exp(-u_post) * denom)

        c0 = r_post * r_pre * w0[0]
        c1 = r_post * (p1[0] - r_pre * w0[0])
        c2 = 1.0 - r_post * p1[0]
        # Convex partition of unity: c0, c1, c2 >= 0 and c0 + c1 + c2 == 1
        assert (c0 >= -1e-7).all() and (c1 >= -1e-7).all() and (c2 >= -1e-7).all()
        assert torch.allclose(c0 + c1 + c2, torch.ones_like(c0), atol=1e-6)

        p_all = cell.laplace_features(dt)
        psi = cell.phase_x(x) * (1.0 + cell.phase_p(p_all))
        theta = dt[0] * cell.omega[0] + psi[0]
        rot = torch.complex(torch.cos(theta), torch.sin(theta))
        h_r, h_i = hx.chunk(2, dim=1)
        g1_r, g1_i, g2_r, g2_i = g12.chunk(4, dim=1)
        z_prev = torch.complex(h_r, h_i)
        g1c = torch.complex(g1_r, g1_i)
        g2c = torch.complex(g2_r, g2_i)
        z_new = rot * (c0 * z_prev + c1 * g1c) + c2 * g2c
        h_explicit = torch.cat((z_new.real, z_new.imag), dim=1)

        assert torch.allclose(h_fast, h_explicit, atol=1e-6)
        assert torch.allclose(g_out, torch.cat((c0, c0), dim=1), atol=1e-6)
        assert torch.allclose(gd_out, g_out * (1.0 - g_out), atol=1e-6)


def test_theorem1_lyapunov_invariance_and_extreme_stiff_stability():
    """Verify ||z^(m)||_2 <= sqrt(2) and finite forward/backward for dt up to 1e5 and kappa >= 1e8."""
    torch.manual_seed(0)
    cell = MSERCfCCell(input_size=4, hidden_size=32, backbone_units=64)
    # Push rate anchors to extreme stiffness ratio >= 1e8 (exp(9.5) / exp(-12.5) = exp(22) ~= 3.58e9)
    with torch.no_grad():
        cell.log_rate_anchor[0, 0, :16] = torch.linspace(-12.5, 9.5, 16)
    hx = cell.initial_state(8, torch.device("cpu"), torch.float32)

    extreme_dts = [0.0, 1e-6, 1e-4, 1e-2, 1.0, 1e2, 1e4, 1e5]
    x = torch.randn(8, len(extreme_dts), 4, requires_grad=True)
    dt = torch.tensor(extreme_dts, dtype=torch.float32).unsqueeze(0).expand(8, -1)

    cur = hx
    for k in range(len(extreme_dts)):
        cur, g, gd = cell(x[:, k], cur, dt[:, k], return_diag=True)
        assert torch.isfinite(cur).all()
        assert torch.isfinite(g).all() and (g >= -1e-7).all() and (g <= 1.0 + 1e-7).all()
        assert torch.isfinite(gd).all() and (gd >= -1e-7).all()
        mode_norms = torch.hypot(cur[:, :16], cur[:, 16:])
        assert float(mode_norms.max().item()) <= math.sqrt(2.0) + 1e-5

    # Also test gradient flow through qssa_manifold_project
    p_feat = cell.laplace_features(dt[:, -1:].unsqueeze(0))[0]
    proj = cell.qssa_manifold_project(cur, p_feat)
    loss = (proj ** 2).mean()
    loss.backward()
    assert torch.isfinite(x.grad).all()
    for name, p in cell.named_parameters():
        assert p.grad is not None, f"Parameter {name} received no gradient"
        assert torch.isfinite(p.grad).all(), f"Parameter {name} had non-finite gradient"


def test_theorem2_l_stability_and_qssa_stiff_limit_projection():
    """Verify monotonic Pade-(0,2) L-stability R(-a) -> 0 and Tikhonov-Fenichel QSSA projection."""
    torch.manual_seed(1)
    cell = MSERCfCCell(input_size=3, hidden_size=16, backbone_units=32)
    cell.eval()

    # Part A: L-stability — with zero target g1=g2=0 and zero input, state decays monotonically without oscillation
    with torch.no_grad():
        cell.head_g12.weight.zero_()
        cell.head_g12.bias.zero_()
        cell.omega.zero_()
        cell.log_rate_anchor.fill_(4.0)  # gamma = exp(4) ~= 54.6
        cell.head_gates.weight.zero_()
        cell.head_gates.bias.fill_(0.0)  # kappa_pre = kappa_post = exp(0) = 1.0

        h_init = torch.ones(4, 16) * 0.7
        x_zero = torch.zeros(4, 3)
        prev_val = h_init.clone()
        for dt_val in [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 1e4]:
            h_next, _, _ = cell(x_zero, h_init, torch.full((4,), dt_val), return_diag=False)
            assert (h_next >= 0.0).all()
            assert (h_next <= prev_val + 1e-6).all()
            # Verify exact Strang-split Pade-(0,2) stability factor exp(-a) / (1 + alpha_0 * a)^2
            a_val = dt_val * math.exp(4.0)
            exp_factor = (math.exp(-a_val) if a_val < 18.0 else 0.0) / ((1.0 + cell.RADAU_ALPHA * a_val) ** 2)
            assert torch.allclose(h_next, h_init * exp_factor, atol=1e-5)
            prev_val = h_next
        assert float(prev_val.abs().max().item()) < 1e-12

    # Part B: Tikhonov-Fenichel QSSA manifold projection — fast modes project directly onto g2_fast(h_slow, dt)
    torch.manual_seed(2)
    cell2 = MSERCfCCell(input_size=3, hidden_size=16, backbone_units=32)
    cell2.eval()
    with torch.no_grad():
        # Slow modes 0..3 (gamma = 1e-4), fast modes 4..7 (gamma = 1e4)
        cell2.log_rate_anchor[0, 0, :4] = math.log(1e-4)
        cell2.log_rate_anchor[0, 0, 4:] = math.log(1e4)
        h_init = torch.randn(4, 16).clamp(-0.8, 0.8)
        x_zero = torch.zeros(4, 3)
        dt_big = torch.full((4,), 10.0)  # fast a = 1e5 >> 1, slow a = 1e-3 << 1
        h_out, _, _ = cell2(x_zero, h_init, dt_big, return_diag=False)

        _, in_emb, _, _, _, _, _, sq_h = cell2.compute_preloop_tensors(
            x_zero.unsqueeze(0), dt_big.reshape(1, 4, 1)
        )
        # Slow modes survive (~1.0) while fast modes are damped by (1 - lambda_fast)
        assert float(sq_h[0, :, :4].min().item()) > 0.99
        assert float(sq_h[0, :, 4:8].max().item()) < 0.35
        z = torch.nn.functional.silu(
            in_emb[0] + torch.nn.functional.linear(sq_h[0] * h_init, cell2.h_proj.weight)
        )
        g12 = torch.tanh(cell2.head_g12(z))
        _, _, g2_r, g2_i = g12.chunk(4, dim=1)
        # Fast real parts (4..7) and fast imag parts (12..15) project directly onto g2_fast
        fast_err_r = float((h_out[:, 4:8] - g2_r[:, 4:8]).abs().max().item())
        fast_err_i = float((h_out[:, 12:16] - g2_i[:, 4:8]).abs().max().item())
        assert max(fast_err_r, fast_err_i) < 1e-4, f"QSSA projection error {max(fast_err_r, fast_err_i):.2e}"


def test_theorem3_autonomous_continuity_and_semigroup_consistency():
    """Verify exact lim_{dt->0+} Phi_dt(h, 0) = h, discrete impulse at x!=0, and linear semigroup law."""
    torch.manual_seed(3)
    cell = MSERCfCCell(input_size=4, hidden_size=24, backbone_units=48)
    cell.eval()

    with torch.no_grad():
        h0 = torch.randn(6, 24).clamp(-0.9, 0.9)
        x_zero = torch.zeros(6, 4)

        # 1. Exact dt = 0 identity for autonomous flow (with ALL Phase 2 components enabled!)
        h_dt0, _, _ = cell(x_zero, h0, torch.zeros(6), return_diag=False)
        assert torch.allclose(h_dt0, h0, atol=1e-6)

        # 2. O(dt) convergence as dt -> 0+
        e1 = (cell(x_zero, h0, torch.full((6,), 1e-4), return_diag=False)[0] - h0).abs().max().item()
        e2 = (cell(x_zero, h0, torch.full((6,), 1e-5), return_diag=False)[0] - h0).abs().max().item()
        assert e2 < 0.2 * e1 + 1e-6

        # 3. Discrete micro-burst impulse responsiveness when x != 0 at dt = 0
        x_event = torch.ones(6, 4)
        h_event, _, _ = cell(x_event, h0, torch.zeros(6), return_diag=False)
        assert float((h_event - h0).abs().max().item()) > 0.05

        # 4a. Exact semigroup composition Phi_{dt1+dt2}(h) == Phi_{dt2}(Phi_{dt1}(h))
        #     on real-memory even modes (omega = 0) with constant drive g1=g2=g* and r_pre=r_post=1
        cell_sg = MSERCfCCell(
            input_size=4, hidden_size=24, backbone_units=48,
            use_radau_resolvent=False, use_input_gated_impulse=True, use_qssa_corrector=False,
        )
        cell_sg.eval()
        cell_sg.head_g12.weight.zero_()
        # Set g1_r = g2_r and g1_i = g2_i (constant drive g*)
        g_r = torch.randn(12) * 0.5
        g_i = torch.randn(12) * 0.5
        cell_sg.head_g12.bias[:12].copy_(g_r)
        cell_sg.head_g12.bias[12:24].copy_(g_i)
        cell_sg.head_g12.bias[24:36].copy_(g_r)
        cell_sg.head_g12.bias[36:48].copy_(g_i)
        dt1, dt2 = 0.7, 1.3
        h_seq, _, _ = cell_sg(x_zero, h0, torch.full((6,), dt1), return_diag=False)
        h_seq, _, _ = cell_sg(x_zero, h_seq, torch.full((6,), dt2), return_diag=False)
        h_direct, _, _ = cell_sg(x_zero, h0, torch.full((6,), dt1 + dt2), return_diag=False)
        # Even real-memory modes (indices 0:12:2 and 12:24:2) satisfy exact semigroup
        assert torch.allclose(h_seq[:, 0:12:2], h_direct[:, 0:12:2], atol=1e-5)
        assert torch.allclose(h_seq[:, 12:24:2], h_direct[:, 12:24:2], atol=1e-5)

        # 4b. Exact semigroup across ALL modes (including omega != 0) under free SO(2) flow (g* = 0)
        cell_sg.head_g12.bias.zero_()
        h_seq0, _, _ = cell_sg(x_zero, h0, torch.full((6,), dt1), return_diag=False)
        h_seq0, _, _ = cell_sg(x_zero, h_seq0, torch.full((6,), dt2), return_diag=False)
        h_dir0, _, _ = cell_sg(x_zero, h0, torch.full((6,), dt1 + dt2), return_diag=False)
        assert torch.allclose(h_seq0, h_dir0, atol=1e-5)


def test_decoupled_ablation_flags_masks_and_forward_ad():
    """Verify all 4 Phase 2 ablation flags, obs_mask/step_mask parity, and forward-AD work cleanly."""
    spec = P2_BENCHMARKS["vdp_stiff"]
    x = torch.randn(4, 10, spec.in_features)
    dt = torch.rand(4, 10) * 2.0 + 1e-3
    dt[:, 0] = 0.0

    configs = [
        dict(use_radau_resolvent=True, use_input_gated_impulse=True, use_qssa_corrector=True, use_wide_spectrum=True),
        dict(use_radau_resolvent=False, use_input_gated_impulse=True, use_qssa_corrector=True, use_wide_spectrum=True),
        dict(use_radau_resolvent=True, use_input_gated_impulse=False, use_qssa_corrector=True, use_wide_spectrum=True),
        dict(use_radau_resolvent=True, use_input_gated_impulse=True, use_qssa_corrector=False, use_wide_spectrum=True),
        dict(use_radau_resolvent=True, use_input_gated_impulse=True, use_qssa_corrector=True, use_wide_spectrum=False),
    ]
    for cfg in configs:
        m = StandaloneMSERCfC(spec, **cfg)
        m.eval()
        out, diag = m.forward_with_diagnostics(x, dt)
        assert out.shape == (4, 10, spec.out_features)
        assert torch.isfinite(out).all()
        assert diag["gates"].shape == (4, 10, spec.hidden_size)
        assert diag["gate_deriv"].shape == (4, 10, spec.hidden_size)
        assert diag["valid_mask"].shape == (4, 10)
        assert len(diag["hiddens"]) == 10
        # Verify forward() and forward_with_diagnostics() match identically
        out_fast = m(x, dt)
        assert torch.allclose(out, out_fast, atol=1e-6)

    # Verify obs_mask (PhysioNet 2012: 41 raw channels -> 82 in_features) & step_mask (XOR)
    spec_phys = BENCHMARKS["physionet2012"]
    m_phys = StandaloneMSERCfC(spec_phys)
    m_phys.eval()
    x_p = torch.randn(3, 12, 41)
    m_p = (torch.rand(3, 12, 41) > 0.7).float()
    dt_p = torch.rand(3, 12) + 0.01
    out_p, _ = m_phys.forward_with_diagnostics(x_p, dt_p, obs_mask=m_p)
    out_p_fast = m_phys(x_p, dt_p, obs_mask=m_p)
    assert out_p.shape == (3, spec_phys.out_features)
    assert torch.isfinite(out_p).all()
    assert torch.allclose(out_p, out_p_fast, atol=1e-6)

    spec_xor = BENCHMARKS["xor_multiscale"]
    m_xor = StandaloneMSERCfC(spec_xor)
    m_xor.eval()
    x_x = torch.randn(4, 15, spec_xor.in_features)
    dt_x = torch.rand(4, 15) + 1e-3
    sm_x = torch.ones(4, 15)
    sm_x[:, 10:] = 0.0
    out_x = m_xor(x_x, dt_x, step_mask=sm_x)
    out_x_d, _ = m_xor.forward_with_diagnostics(x_x, dt_x, step_mask=sm_x)
    assert out_x.shape == (4, spec_xor.out_features)
    assert torch.allclose(out_x, out_x_d, atol=1e-6)

    # Verify exact PyTorch forward-mode AD (fwAD.dual_level) w.r.t. timespans
    m_ad = StandaloneMSERCfC(spec)
    m_ad.eval()
    dt_t = torch.rand(2, 8) * 1.5 + 0.05
    tangent = torch.zeros_like(dt_t)
    tangent[:, 3] = dt_t[:, 3]  # d/d(ln dt_3)
    with fwAD.dual_level():
        dt_dual = fwAD.make_dual(dt_t, tangent)
        _, diag_dual = m_ad.forward_with_diagnostics(torch.randn(2, 8, spec.in_features), dt_dual)
        h_stacked = torch.stack(diag_dual["hiddens"], dim=1)
        dh = fwAD.unpack_dual(h_stacked).tangent
        assert dh is not None and torch.isfinite(dh).all()
        assert float(dh[:, 3].abs().max().item()) > 1e-6
        assert float(dh[:, :3].abs().max().item()) == 0.0  # Strict causality!
