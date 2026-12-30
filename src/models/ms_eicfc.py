"""Multi-Scale Spectral Exponential-Integrator Closed-form Cell (MS-EICfC).

A novel, standalone, solver-free closed-form continuous-time recurrent cell
derived from first principles to resolve extreme multi-scale inter-event time-gap
(dt) variability across [1e-3, 1e2] and beyond.

Core mathematical components:
1. Exact Co-Rotating First-Order-Hold (FOH) Exponential Integrator (phi_0, phi_1):
   Analytically integrates the linearly-ramped complex liquid ODE in the
   co-rotating frame, yielding strictly non-negative convex weights
   w_0 = exp(-a), w_1 = phi_1(-a) - exp(-a), w_2 = 1 - phi_1(-a) with
   O(dt^3) local accuracy, exact dt -> 0+ identity continuity, exact semigroup
   consistency, and heavy-tailed O(1/(gamma*dt)) gradient flow on large gaps.
2. Mixed Real-Memory + Complex-Conjugate SO(2) Rotational Eigenmodes:
   Pairs hidden channels into M = H/2 complex eigenmodes (half initialized as
   overdamped real-memory modes omega_m = 0 for phase-invariant retention across
   arbitrary random gaps, half as damped-oscillatory SO(2) modes) with
   unconditional Lyapunov invariance (||z^(m)||_2 <= sqrt(2)).
3. Haar-Invariant Log-Uniform Spectral Rate & Frequency Bank:
   Spans learnable characteristic decay rates gamma_m across [1e-3, 10^2.5] on
   both real and oscillatory branches so active unsaturated bandwidth and
   log-time Fisher sensitivity remain scale-uniform across all decades of dt.
4. Bounded Laplace-FiLM Spectral Time Conditioning:
   Uses strictly bounded monotone Laplace probes 2*(1 - exp(-kappa_j * dt)) - 1
   in [-1, 1]^8 to multiplicatively and additively modulate the incoming input
   drive (bilinear x_k * L(dt_k) conditioning) outside the recurrent loop.
5. Symmetric SO(2)-Equivariant Strang-Split Event-Impulse & Phase-Kick Operator:
   Unifies algebraically collapsed pre-flow / post-flow survival gates
   (om_pre, om_post) with a bilinear causal unitary SO(2) Dirac phase impulse
   exp(i * psi_m(x_k, dt_k)) and bounded learnable initial condition h_0,
   preserving exact unit modulus (|e^{i theta}| = 1) and Lyapunov boundedness.
"""

import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn

from src.benchmark.config import BenchmarkSpec
from src.models.base import ContinuousSequenceModel
from src.models.cfc_2022 import _get_activation


def phi1_neg(a: torch.Tensor, exp_neg_a: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Smooth, exact evaluation of phi_1(-a) = (1 - exp(-a)) / a for a >= 0.

    Uses a 4th-order Taylor continuation for a < 1e-3 with safe denominator
    masking so both values and autograd derivatives are exact and finite at a = 0.
    """
    small = a < 1e-3
    a_safe = torch.where(small, torch.ones_like(a), a)
    if exp_neg_a is None:
        exact = -torch.expm1(-a_safe) / a_safe
    else:
        exact = (1.0 - exp_neg_a) / a_safe
    taylor = 1.0 - a * (0.5 - a * ((1.0 / 6.0) - a * (1.0 / 24.0)))
    return torch.where(small, taylor, exact)


class MSEICfCCell(nn.Module):
    """Standalone O(1)-per-step Multi-Scale Spectral Exponential-Integrator Cell."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        backbone_units: int = 128,
        backbone_layers: int = 1,
        backbone_dr: float = 0.0,
        backbone_activation: str = "silu",
        num_laplace_probes: int = 8,
        use_foh: bool = True,
        use_rotation: bool = True,
        use_haar_init: bool = True,
        use_laplace_probe: bool = True,
        use_impulse: bool = True,
    ):
        super().__init__()
        if hidden_size % 2 != 0:
            raise ValueError(f"MS-EICfC requires even hidden_size, got {hidden_size}")
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_modes = hidden_size // 2
        self.backbone_units = backbone_units
        self.num_laplace_probes = num_laplace_probes if use_laplace_probe else 0
        self.use_foh = use_foh
        self.use_rotation = use_rotation
        self.use_haar_init = use_haar_init
        self.use_laplace_probe = use_laplace_probe
        self.use_impulse = use_impulse
        self.use_phase_impulse = use_rotation and use_impulse

        # Fixed log-uniform Laplace-kernel probe rates spanning [10^-2.5, 10^3.0]
        if self.use_laplace_probe:
            probe_rates = torch.logspace(-2.5, 3.0, steps=num_laplace_probes, dtype=torch.float32)
            self.register_buffer("laplace_rates", probe_rates.view(1, 1, num_laplace_probes))
        else:
            self.register_buffer("laplace_rates", torch.empty(1, 1, 0, dtype=torch.float32))

        act_cls = _get_activation(backbone_activation)
        self.backbone_activation = backbone_activation
        self._use_fast_silu = backbone_activation == "silu"

        # Separate contiguous causal input + Laplace-FiLM projections (zero slice overhead):
        # in_embed = (1 + 0.5 * tanh(in_p_scale(p))) * in_x_proj(x) + in_p_bias(p)
        self.in_x_proj = nn.Linear(input_size, backbone_units, bias=not self.use_laplace_probe)
        if self.use_laplace_probe:
            self.in_p_scale = nn.Linear(self.num_laplace_probes, backbone_units, bias=True)
            self.in_p_bias = nn.Linear(self.num_laplace_probes, backbone_units, bias=True)
        else:
            self.in_p_scale = None
            self.in_p_bias = None

        # Causal bilinear unitary SO(2) Dirac phase-impulse operator:
        # psi_m(x_k, dt_k) = phase_x(x_k) * (1 + phase_p(p_k))
        if self.use_phase_impulse:
            self.phase_x = nn.Linear(input_size, self.num_modes, bias=False)
            self.phase_p = (
                nn.Linear(self.num_laplace_probes, self.num_modes, bias=True)
                if self.use_laplace_probe
                else None
            )
            self.phase_drop = (
                nn.Dropout(backbone_dr) if (backbone_dr > 0.0 and backbone_layers > 1) else None
            )
        else:
            self.phase_x = None
            self.phase_p = None
            self.phase_drop = None

        self.h_proj = nn.Linear(hidden_size, backbone_units, bias=False)
        self.first_act = act_cls()

        tail_layers: List[nn.Module] = []
        for _ in range(1, backbone_layers):
            tail_layers.append(nn.Linear(backbone_units, backbone_units))
            tail_layers.append(act_cls())
            if backbone_dr > 0.0:
                tail_layers.append(nn.Dropout(backbone_dr))
        self.backbone_tail = nn.Sequential(*tail_layers) if tail_layers else None

        # Compact heads: [g1(H), g2(H)] and [om_pre(M), om_post(M)] -> total 3*H < 4*H of DFA-CfN
        self.head_g12 = nn.Linear(backbone_units, 2 * hidden_size)
        self.head_gates = nn.Linear(backbone_units, hidden_size)

        # Bounded learnable initial state tanh(h0_raw) strictly inside Lyapunov invariant ball
        self.h0_raw = nn.Parameter(torch.zeros(1, hidden_size))

        # Mixed real-memory (even modes, omega=0) + oscillatory (odd modes) Haar spectrum
        half = self.num_modes // 2
        if self.use_haar_init:
            rho_half = torch.linspace(math.log(1e-3), math.log(10.0 ** 2.5), half)
            rho_init = torch.empty(self.num_modes, dtype=torch.float32)
            rho_init[0::2] = rho_half
            rho_init[1::2] = rho_half
            if self.num_modes % 2 == 1:
                rho_init[-1] = math.log(1.0)

            omega_init = torch.zeros(self.num_modes, dtype=torch.float32)
            signs = torch.tensor(
                [1.0 if i % 2 == 0 else -1.0 for i in range(half)], dtype=torch.float32
            )
            omega_init[1 : 2 * half : 2] = torch.logspace(-2.3, 0.0, steps=half, dtype=torch.float32) * signs
        else:
            rho_init = torch.zeros(self.num_modes, dtype=torch.float32)
            omega_init = torch.zeros(self.num_modes, dtype=torch.float32)

        self.log_rate_anchor = nn.Parameter(rho_init.view(1, 1, self.num_modes))
        self.omega = nn.Parameter(omega_init.view(1, 1, self.num_modes))

        # Principled multi-scale & L1-Lipschitz initialization
        with torch.no_grad():
            if self.in_p_scale is not None and self.in_p_bias is not None:
                self.in_p_scale.weight.mul_(0.1)
                self.in_p_scale.bias.zero_()
                self.in_p_bias.bias.zero_()

            # Multi-scale survival gate bias: slow modes more persistent (+2.5 -> -0.5)
            if self.use_haar_init and half > 0:
                bias_half = torch.linspace(2.5, -0.5, half)
                b_mode = torch.empty(self.num_modes, dtype=torch.float32)
                b_mode[0::2] = bias_half
                b_mode[1 : 2 * half : 2] = bias_half
                if self.num_modes % 2 == 1:
                    b_mode[-1] = 1.0
                self.head_gates.bias[: self.num_modes].copy_(b_mode)
                self.head_gates.bias[self.num_modes :].copy_(b_mode)
            else:
                self.head_gates.bias.fill_(1.0)

            # L1-Lipschitz dimension-invariant phase impulse init: |psi(x)| <= pi * ||x||_inf
            if self.phase_x is not None:
                l1_scale = math.pi / float(max(input_size, 1))
                nn.init.uniform_(self.phase_x.weight, -l1_scale, l1_scale)
                # Keep oscillatory odd modes gentle at init so continuous omega*dt tracking is clean
                self.phase_x.weight[1::2].mul_(0.05)
                if self.phase_p is not None:
                    self.phase_p.weight.mul_(0.25)
                    self.phase_p.bias.zero_()

            # Gentle real-axis initial state on even real-memory modes (strictly inside Lyapunov ball)
            if self.use_impulse:
                self.h0_raw[0, 0::4].fill_(0.5)

    def initial_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Return initial hidden state strictly inside the Lyapunov invariant ball."""
        if self.use_impulse:
            return torch.tanh(self.h0_raw).to(device=device, dtype=dtype).expand(batch_size, -1)
        return torch.zeros((batch_size, self.hidden_size), device=device, dtype=dtype)

    def laplace_features(self, ts_pos: torch.Tensor) -> torch.Tensor:
        """Compute bounded monotone Laplace probes 2*(1 - exp(-kappa * dt)) - 1 in [-1, 1]."""
        z = torch.clamp(ts_pos.unsqueeze(-1) * self.laplace_rates, max=30.0)
        p = -torch.expm1(-z)
        return 2.0 * p - 1.0

    def compute_input_and_phase(
        self, x_eff: torch.Tensor, ts_pos: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Vectorized causal Laplace-FiLM input embedding and unitary SO(2) phase impulse."""
        x_lin = self.in_x_proj(x_eff)
        if self.use_laplace_probe and self.in_p_scale is not None and self.in_p_bias is not None:
            p_all = self.laplace_features(ts_pos)
            s_in = 2.0 * torch.tanh(0.5 * self.in_p_scale(p_all))
            in_emb = (1.0 + s_in) * x_lin + self.in_p_bias(p_all)
        else:
            p_all = None
            in_emb = x_lin

        if self.use_phase_impulse and self.phase_x is not None:
            psi = self.phase_x(x_eff)
            if p_all is not None and self.phase_p is not None:
                psi = psi * (1.0 + self.phase_p(p_all))
            if self.phase_drop is not None:
                psi = self.phase_drop(psi)
        else:
            psi = None
        return in_emb, psi

    def compute_spectral_kernels(
        self, ts_pos: torch.Tensor, psi: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Compute causal O(1)-per-step FOH exponential-integrator and complex SO(2) kernels."""
        ts_3d = ts_pos.unsqueeze(-1)  # (B, T, 1)
        gamma = torch.exp(torch.clamp(self.log_rate_anchor, -9.0, 7.0))  # (1, 1, M)
        a = ts_3d * gamma  # (B, T, M) >= 0
        # Flush a >= 30 (exp(-30) < 1e-13 << float32 eps) to exact 0.0 to prevent x86 subnormal stalls
        # while keeping exact unclamped `a` in phi1_neg so its O(1/a) algebraic tail is preserved.
        w0 = torch.where(a < 30.0, torch.exp(-torch.clamp(a, max=30.0)), torch.zeros_like(a))
        if self.use_foh:
            p1 = phi1_neg(a, w0)
        else:
            p1 = w0

        if self.use_rotation:
            theta = ts_3d * self.omega
            if psi is not None:
                theta = theta + psi
            rot_m = torch.complex(torch.cos(theta), torch.sin(theta))  # (B, T, M) complex64
        else:
            rot_m = None

        return a, w0, p1, rot_m

    def step_with_kernels(
        self,
        in_embed: torch.Tensor,
        hx: torch.Tensor,
        w0_m: torch.Tensor,
        p1_m: torch.Tensor,
        rot_m: Optional[torch.Tensor],
        a_m: Optional[torch.Tensor] = None,
        return_diag: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Execute one O(H) closed-form co-rotating FOH + symmetric impulse step."""
        B = hx.size(0)
        M = self.num_modes
        pre_act = in_embed + nn.functional.linear(hx, self.h_proj.weight)
        z = nn.functional.silu(pre_act) if self._use_fast_silu else self.first_act(pre_act)
        if self.backbone_tail is not None:
            z = self.backbone_tail(z)

        g12 = torch.tanh(nn.functional.linear(z, self.head_g12.weight, self.head_g12.bias))

        if self.use_impulse:
            gates_raw = nn.functional.linear(z, self.head_gates.weight, self.head_gates.bias)
            # Survival weights om_pre = 1 - beta_pre, om_post = 1 - beta_post in (0, 1)
            om_pre, om_post = torch.sigmoid(gates_raw).chunk(2, dim=1)  # each (B, M)
            c0 = (om_post * om_pre) * w0_m
            omp_p1 = om_post * p1_m
        else:
            om_pre = None
            om_post = None
            c0 = w0_m
            omp_p1 = p1_m

        c1 = omp_p1 - c0
        c2 = 1.0 - omp_p1

        if self.use_rotation and rot_m is not None:
            # Zero-copy complex representation on C^M ~= R^{2M}: interleaved (re_m, im_m) pairs
            z_prev = torch.view_as_complex(hx.view(B, M, 2))
            g1_c, g2_c = torch.view_as_complex(g12.view(B, 2, M, 2)).unbind(1)
            z_new = rot_m * (c0 * z_prev + c1 * g1_c) + c2 * g2_c
            new_hidden = torch.view_as_real(z_new).reshape(B, self.hidden_size)
        else:
            hx_m2 = hx.view(B, M, 2)
            g1_m2, g2_m2 = g12.view(B, 2, M, 2).unbind(1)
            new_hidden = (
                c0.unsqueeze(-1) * hx_m2
                + c1.unsqueeze(-1) * g1_m2
                + c2.unsqueeze(-1) * g2_m2
            ).reshape(B, self.hidden_size)

        if not return_diag:
            return new_hidden, None, None

        # Standardized mechanistic diagnostic tensors (only computed during eval diagnostics)
        assert a_m is not None
        w1_m = torch.clamp(p1_m - w0_m, min=0.0)
        cont_sens = torch.maximum(a_m * w0_m, w1_m)
        if self.use_impulse:
            assert om_pre is not None and om_post is not None
            bp_m = 1.0 - om_pre
            bo_m = 1.0 - om_post
            eff_gate_m = c0
            gate_deriv_m = (
                om_post * om_pre * cont_sens
                + 0.5 * (bp_m * om_pre + bo_m * om_post)
            )
        else:
            eff_gate_m = w0_m
            gate_deriv_m = cont_sens
        return (
            new_hidden,
            eff_gate_m.repeat_interleave(2, dim=1),
            gate_deriv_m.repeat_interleave(2, dim=1),
        )

    def forward(
        self, inp: torch.Tensor, hx: torch.Tensor, ts: torch.Tensor, return_diag: bool = True
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Single-step online recurrence interface (O(1) w.r.t. sequence length)."""
        batch_size = inp.size(0)
        ts_2d = torch.clamp(ts.reshape(batch_size, 1), min=0.0)
        in_emb_3d, psi_3d = self.compute_input_and_phase(inp.unsqueeze(1), ts_2d)
        a_3d, w0_3d, p1_3d, rot_3d = self.compute_spectral_kernels(ts_2d, psi=psi_3d)
        return self.step_with_kernels(
            in_emb_3d[:, 0],
            hx,
            w0_3d[:, 0],
            p1_3d[:, 0],
            rot_3d[:, 0] if rot_3d is not None else None,
            a_m=a_3d[:, 0],
            return_diag=return_diag,
        )


class StandaloneMSEICfC(ContinuousSequenceModel):
    """Standalone sequence model wrapping MSEICfCCell (use_mixed=False)."""

    def __init__(
        self,
        spec: BenchmarkSpec,
        use_foh: bool = True,
        use_rotation: bool = True,
        use_haar_init: bool = True,
        use_laplace_probe: bool = True,
        use_impulse: bool = True,
    ):
        super().__init__()
        self.spec = spec
        self.in_features = spec.in_features
        self.hidden_size = spec.hidden_size
        self.out_features = spec.out_features
        self.return_sequences = spec.return_sequences

        self.rnn_cell = MSEICfCCell(
            input_size=spec.in_features,
            hidden_size=spec.hidden_size,
            backbone_units=spec.backbone_units,
            backbone_layers=spec.backbone_layers,
            backbone_dr=spec.backbone_dr,
            backbone_activation=spec.backbone_activation,
            use_foh=use_foh,
            use_rotation=use_rotation,
            use_haar_init=use_haar_init,
            use_laplace_probe=use_laplace_probe,
            use_impulse=use_impulse,
        )
        self.fc = nn.Linear(spec.hidden_size, spec.out_features)

    def time_pathway_parameters(self):
        """Yield parameters governing temporal rates, frequencies, Laplace-FiLM, and impulse gates."""
        for name, param in self.named_parameters():
            if any(
                key in name.lower()
                for key in ("log_rate", "omega", "head_gates", "in_p_", "phase_")
            ):
                yield param

    def _forward_fill_inputs(
        self, x: torch.Tensor, obs_mask: torch.Tensor, ts_pos: torch.Tensor
    ) -> torch.Tensor:
        """Causal forward-fill over observed channels without GEMMs, enabling vectorized input projection."""
        batch_size, seq_len, true_in_features = x.shape
        x_list = x.transpose(0, 1).contiguous().unbind(0)
        m_list = obs_mask.transpose(0, 1).contiguous().unbind(0)
        ts_list = ts_pos.transpose(0, 1).contiguous().unbind(0)
        fwd_in = torch.zeros((batch_size, true_in_features), device=x.device, dtype=x.dtype)
        t_since = torch.zeros((batch_size, true_in_features), device=x.device, dtype=x.dtype)
        need_ts = true_in_features * 2 < self.in_features
        steps: List[torch.Tensor] = []
        for t in range(seq_len):
            m_t = m_list[t]
            if m_t.size(-1) == true_in_features:
                fwd_in = m_t * x_list[t] + (1.0 - m_t) * fwd_in
                if need_ts:
                    t_since = (ts_list[t].unsqueeze(1) + t_since) * (1.0 - m_t)
                    steps.append(torch.cat((fwd_in, t_since, m_t), dim=1))
                else:
                    steps.append(torch.cat((fwd_in, m_t), dim=1))
            else:
                steps.append(torch.cat((x_list[t], m_t), dim=1))
        return torch.stack(steps, dim=1)

    def _run_sequence(
        self,
        x: torch.Tensor,
        timespans: torch.Tensor,
        obs_mask: Optional[torch.Tensor] = None,
        step_mask: Optional[torch.Tensor] = None,
        collect_diag: bool = False,
        retain_hidden_grads: bool = False,
    ):
        device = x.device
        batch_size, seq_len, _ = x.shape
        cell = self.rnn_cell
        h_state = cell.initial_state(batch_size, device=device, dtype=x.dtype)
        ts_pos = torch.clamp(timespans, min=0.0)  # (B, T)

        # Causal mask-forwarding + fully vectorized Laplace-FiLM & spectral kernels over (B, T)
        if obs_mask is not None:
            with torch.no_grad():
                x_eff = self._forward_fill_inputs(x, obs_mask, ts_pos)
                cur_m_3d = obs_mask.max(dim=-1, keepdim=True).values > 0.5
                has_any_obs = cur_m_3d.any(dim=1).to(dtype=x.dtype)
            cur_m_list = cur_m_3d.transpose(0, 1).contiguous().unbind(0)
            h_fwd = torch.zeros((batch_size, self.hidden_size), device=device, dtype=x.dtype)
        else:
            x_eff = x
            cur_m_list = None
            has_any_obs = None
            h_fwd = None

        in_emb_3d, psi_3d = cell.compute_input_and_phase(x_eff, ts_pos)
        a_3d, w0_3d, p1_3d, rot_3d = cell.compute_spectral_kernels(ts_pos, psi=psi_3d)

        in_emb_list = in_emb_3d.transpose(0, 1).contiguous().unbind(0)
        w0_list = w0_3d.transpose(0, 1).contiguous().unbind(0)
        p1_list = p1_3d.transpose(0, 1).contiguous().unbind(0)
        rot_list = rot_3d.transpose(0, 1).contiguous().unbind(0) if rot_3d is not None else None
        a_list = a_3d.transpose(0, 1).contiguous().unbind(0) if collect_diag else None

        sm_list = (
            (step_mask > 0.5).transpose(0, 1).contiguous().unsqueeze(-1).unbind(0)
            if (step_mask is not None and obs_mask is None)
            else None
        )

        hidden_seq: List[torch.Tensor] = []
        gates_list: List[torch.Tensor] = []
        gderiv_list: List[torch.Tensor] = []

        for t in range(seq_len):
            h_cand, gate_t, gderiv_t = cell.step_with_kernels(
                in_emb_list[t],
                h_state,
                w0_list[t],
                p1_list[t],
                rot_list[t] if rot_list is not None else None,
                a_m=a_list[t] if a_list is not None else None,
                return_diag=collect_diag,
            )

            if sm_list is not None:
                h_state = torch.where(sm_list[t], h_cand, h_state)
            else:
                h_state = h_cand

            if collect_diag:
                if retain_hidden_grads and h_state.requires_grad:
                    h_state.retain_grad()
                assert gate_t is not None and gderiv_t is not None
                gates_list.append(gate_t)
                gderiv_list.append(gderiv_t)
                hidden_seq.append(h_state)
            elif self.return_sequences:
                hidden_seq.append(h_state)

            if cur_m_list is not None:
                assert h_fwd is not None
                h_fwd = torch.where(cur_m_list[t], h_state, h_fwd)

        if self.return_sequences:
            readout = self.fc(torch.stack(hidden_seq, dim=1))
        elif cur_m_list is not None:
            assert h_fwd is not None and has_any_obs is not None
            readout = has_any_obs * self.fc(h_fwd)
        else:
            readout = self.fc(h_state)

        if not collect_diag:
            return readout, None

        if step_mask is not None:
            valid_mask = step_mask.float()
        elif obs_mask is not None:
            valid_mask, _ = torch.max(obs_mask, dim=-1)
        else:
            valid_mask = torch.ones((batch_size, seq_len), device=device, dtype=torch.float32)

        diag = {
            "gates": torch.stack(gates_list, dim=1),
            "gate_deriv": torch.stack(gderiv_list, dim=1),
            "hiddens": hidden_seq,
            "valid_mask": valid_mask,
        }
        return readout, diag

    def forward(
        self,
        x: torch.Tensor,
        timespans: torch.Tensor,
        obs_mask: Optional[torch.Tensor] = None,
        step_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out, _ = self._run_sequence(x, timespans, obs_mask, step_mask, collect_diag=False)
        return out

    def forward_with_diagnostics(
        self,
        x: torch.Tensor,
        timespans: torch.Tensor,
        obs_mask: Optional[torch.Tensor] = None,
        step_mask: Optional[torch.Tensor] = None,
        retain_hidden_grads: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        return self._run_sequence(
            x,
            timespans,
            obs_mask,
            step_mask,
            collect_diag=True,
            retain_hidden_grads=retain_hidden_grads,
        )
