"""Phase 2 solver-based baselines: verbatim ODE-LSTM and Explicit/Implicit Augmented Neural ODEs.

Does NOT modify any Phase 1 model files. Closed-form baselines (cfc_2022, dfa_cfn, ms_eicfc)
are imported verbatim from Phase 1 without alteration.
"""

import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
from torchdiffeq import odeint

from src.benchmark_p2.config import P2BenchmarkSpec
from src.models.base import ContinuousSequenceModel


class VerbatimODELSTMCell(nn.Module):
    """Verbatim PyTorch ODELSTMCell equations from reference_p2/ode_lstms/torch_node_cell.py.

    Uses LSTMCell + 1-hidden-layer Tanh f_node integrated with 3-unfold fixed RK4
    (lines 15-21, 52-74 of reference_p2/ode_lstms/torch_node_cell.py), removing the
    deprecated pytorch_lightning / torchdyn dependencies while keeping the exact
    forward-pass equations intact.
    """

    def __init__(self, input_size: int, hidden_size: int, num_unfolds: int = 3):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_unfolds = num_unfolds
        self.lstm = nn.LSTMCell(input_size, hidden_size)
        self.f_node = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
        )

    def _rk4(self, y: torch.Tensor, delta_t: torch.Tensor) -> torch.Tensor:
        k1 = self.f_node(y)
        k2 = self.f_node(y + k1 * delta_t * 0.5)
        k3 = self.f_node(y + k2 * delta_t * 0.5)
        k4 = self.f_node(y + k3 * delta_t)
        return y + delta_t * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0

    def forward(
        self,
        inp: torch.Tensor,
        hx: Tuple[torch.Tensor, torch.Tensor],
        ts: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        new_h, new_c = self.lstm(inp, hx)
        dt_step = ts.view(-1, 1) * (1.0 / float(self.num_unfolds))
        for _ in range(self.num_unfolds):
            new_h = self._rk4(new_h, dt_step)
        return new_h, new_c


class BaselineODELSTM(ContinuousSequenceModel):
    """Parameter-matched ODE-LSTM baseline wrapping VerbatimODELSTMCell."""

    def __init__(self, spec: P2BenchmarkSpec, hidden_size: int = 76):
        super().__init__()
        self.spec = spec
        self.hidden_size = hidden_size
        self.rnn_cell = VerbatimODELSTMCell(spec.in_features, hidden_size, num_unfolds=3)
        self.fc = nn.Linear(hidden_size, spec.out_features)
        self._nfe_total = 0
        self._n_trajs = 0

    def reset_solver_stats(self) -> None:
        self._nfe_total = 0
        self._n_trajs = 0

    def get_solver_stats(self) -> Dict[str, float]:
        return {
            "solver": "fixed_rk4_3unfold",
            "mean_nfe_per_traj": float(self._nfe_total / max(self._n_trajs, 1)),
        }

    def forward(
        self,
        x: torch.Tensor,
        timespans: torch.Tensor,
        obs_mask: Optional[torch.Tensor] = None,
        step_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        device, dtype = x.device, x.dtype
        h = torch.zeros((B, self.hidden_size), device=device, dtype=dtype)
        c = torch.zeros((B, self.hidden_size), device=device, dtype=dtype)
        x_list = x.transpose(0, 1).contiguous().unbind(0)
        ts_list = torch.clamp(timespans, min=0.0).transpose(0, 1).contiguous().unbind(0)

        outs: List[torch.Tensor] = []
        for t in range(T):
            h, c = self.rnn_cell(x_list[t], (h, c), ts_list[t])
            outs.append(h)

        # 3 unfolds * 4 RK4 evaluations per step
        self._nfe_total += int(B * T * 12)
        self._n_trajs += int(B)
        return self.fc(torch.stack(outs, dim=1))

    def forward_with_diagnostics(
        self,
        x: torch.Tensor,
        timespans: torch.Tensor,
        obs_mask: Optional[torch.Tensor] = None,
        step_mask: Optional[torch.Tensor] = None,
        retain_hidden_grads: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        out = self.forward(x, timespans, obs_mask, step_mask)
        return out, {"gates": None, "gate_deriv": None, "hiddens": [], "valid_mask": None}


class AnalyticMLPVectorField(nn.Module):
    """2-hidden-layer Tanh vector field f(z, u) with fast exact batched analytic Jacobian df/dz."""

    def __init__(self, latent_dim: int, forcing_dim: int, width: int = 144):
        super().__init__()
        self.latent_dim = latent_dim
        self.forcing_dim = forcing_dim
        self.width = width

        self.fc1_z = nn.Linear(latent_dim, width)
        self.fc1_u = nn.Linear(forcing_dim, width, bias=False) if forcing_dim > 0 else None
        self.fc2 = nn.Linear(width, width)
        self.fc3 = nn.Linear(width, latent_dim)
        # Learnable diagonal stabilization rate gamma = softplus(log_damp) > 0
        self.log_damp = nn.Parameter(torch.full((latent_dim,), -2.0))

        # Gentle initial vector field so initial ODE steps are well-conditioned
        with torch.no_grad():
            self.fc3.weight.mul_(0.1)
            self.fc3.bias.zero_()

    def forward(self, z: torch.Tensor, u: Optional[torch.Tensor] = None) -> torch.Tensor:
        pre1 = self.fc1_z(z)
        if self.fc1_u is not None and u is not None:
            pre1 = pre1 + self.fc1_u(u)
        h1 = torch.tanh(pre1)
        h2 = torch.tanh(self.fc2(h1))
        damp = nn.functional.softplus(self.log_damp)
        return self.fc3(h2) - damp * z

    def forward_and_jac(
        self, z: torch.Tensor, u: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (f(z, u), J(z, u) = df/dz) with J of shape (B, D_z, D_z) analytically."""
        pre1 = self.fc1_z(z)
        if self.fc1_u is not None and u is not None:
            pre1 = pre1 + self.fc1_u(u)
        h1 = torch.tanh(pre1)
        s1 = 1.0 - h1 * h1  # (B, W)
        h2 = torch.tanh(self.fc2(h1))
        s2 = 1.0 - h2 * h2  # (B, W)
        damp = nn.functional.softplus(self.log_damp)
        f = self.fc3(h2) - damp * z

        # Chain rule: J = (W3 * s2) @ W2 * s1 @ W1 - diag(damp)
        # W3: (D, W), W2: (W, W), W1: (W, D)
        W3 = self.fc3.weight  # (D, W)
        W2 = self.fc2.weight  # (W, W)
        W1 = self.fc1_z.weight  # (W, D)

        # A2: (B, D, W)
        A2 = W3.unsqueeze(0) * s2.unsqueeze(1)
        # M: (B, D, W) = (A2 @ W2) * s1
        M = torch.matmul(A2, W2) * s1.unsqueeze(1)
        # J: (B, D, D) = M @ W1 - diag(damp)
        J = torch.matmul(M, W1)
        diag_idx = torch.arange(self.latent_dim, device=z.device)
        J[:, diag_idx, diag_idx] = J[:, diag_idx, diag_idx] - damp.unsqueeze(0)
        return f, J


class StiffAugmentedNODE(ContinuousSequenceModel):
    """Augmented Neural ODE supporting BOTH explicit (torchdiffeq dopri5/rk4) and
    implicit L-stable 2-stage SDIRK2 Newton integration over identical vector field weights.
    """

    def __init__(
        self,
        spec: P2BenchmarkSpec,
        solver_mode: str = "implicit",  # "explicit" | "implicit"
        latent_dim: Optional[int] = None,
        mlp_width: int = 112,
        train_max_steps: int = 8,
        eval_max_steps: int = 20,
        newton_iters: int = 5,
    ):
        super().__init__()
        if solver_mode not in ("explicit", "implicit"):
            raise ValueError(f"solver_mode must be 'explicit' or 'implicit', got {solver_mode}")
        self.spec = spec
        self.solver_mode = solver_mode
        self.state_dim = spec.state_dim
        self.forcing_dim = spec.forcing_dim
        self.latent_dim = latent_dim if latent_dim is not None else max(12, spec.state_dim + 4)
        self.aug_dim = self.latent_dim - self.state_dim
        self.train_max_steps = train_max_steps
        self.eval_max_steps = eval_max_steps
        self.newton_iters = newton_iters

        # Map physical initial state y0 into augmented latent coordinates a0
        self.aug_encoder = nn.Sequential(
            nn.Linear(self.state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, self.aug_dim),
            nn.Tanh(),
        )
        self.vf = AnalyticMLPVectorField(self.latent_dim, self.forcing_dim, width=mlp_width)

        # Alexander (1977) 2-stage, 2nd-order L-stable stiffly-accurate SDIRK2 constant
        self.gamma_sdirk = 1.0 - 0.5 * math.sqrt(2.0)

        self._nfe_total = 0
        self._n_trajs = 0
        self._n_steps_total = 0
        self._max_nfe_step = 0
        self._nfe_cap_hits = 0
        self._newton_iters_total = 0
        self._newton_solves = 0

    def reset_solver_stats(self) -> None:
        self._nfe_total = 0
        self._n_trajs = 0
        self._n_steps_total = 0
        self._max_nfe_step = 0
        self._nfe_cap_hits = 0
        self._newton_iters_total = 0
        self._newton_solves = 0

    def get_solver_stats(self) -> Dict[str, object]:
        return {
            "solver_mode": self.solver_mode,
            "mean_nfe_per_traj": float(self._nfe_total / max(self._n_trajs, 1)),
            "mean_nfe_per_step": float(self._nfe_total / max(self._n_steps_total, 1)),
            "max_nfe_single_step": int(self._max_nfe_step),
            "nfe_cap_hits": int(self._nfe_cap_hits),
            "mean_newton_iters": float(
                self._newton_iters_total / max(self._newton_solves, 1)
            )
            if self.solver_mode == "implicit"
            else 0.0,
        }

    def _step_explicit(
        self, z: torch.Tensor, dt_col: torch.Tensor, u: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """Integrate dz/ds = dt * f(z, u) on s in [0, 1] using torchdiffeq dopri5 with strict hard NFE cap."""
        B = z.size(0)
        s_span = torch.tensor([0.0, 1.0], device=z.device, dtype=z.dtype)
        max_steps = self.train_max_steps if self.training else self.eval_max_steps
        # Hard NFE cap includes rejected adaptive steps so stiff step-size underflow never hangs
        max_nfe = 48 if self.training else 120
        step_nfe = [0]

        def _rhs(s, state):
            step_nfe[0] += 1
            if step_nfe[0] > max_nfe:
                raise RuntimeError("Explicit dopri5 NFE cap exceeded")
            out = dt_col * self.vf(state, u)
            if not torch.isfinite(out).all() or out.abs().max().item() > 1e5:
                raise RuntimeError("Explicit dopri5 stiff blow-up")
            return out

        try:
            sol = odeint(
                _rhs,
                z,
                s_span,
                method="dopri5",
                rtol=1e-3,
                atol=1e-4,
                options={"max_num_steps": max_steps},
            )
            z_next = sol[-1]
            if not torch.isfinite(z_next).all() or z_next.abs().max().item() > 1e4:
                raise RuntimeError("Explicit dopri5 state overflow")
        except Exception:
            # Log explicit solver NFE cap / stiff blow-up hit and execute smooth-bounded 2-step RK4 fallback
            self._nfe_cap_hits += 1
            sub = 2
            # Smoothly cap effective step increment magnitude so autograd stays finite (0 NaN/Inf)
            # while authentically preserving explicit-solver stiff inaccuracy & NFE cap telemetry
            def _bounded_step(cur_z: torch.Tensor, h_eff: torch.Tensor) -> torch.Tensor:
                raw_dz = h_eff * self.vf(cur_z, u)
                return 50.0 * torch.tanh(raw_dz / 50.0)

            h = dt_col / float(sub)
            cur = z
            for _ in range(sub):
                k1 = _bounded_step(cur, h)
                k2 = _bounded_step(cur + 0.5 * k1, h)
                k3 = _bounded_step(cur + 0.5 * k2, h)
                k4 = _bounded_step(cur + k3, h)
                cur = 100.0 * torch.tanh((cur + (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0) / 100.0)
                step_nfe[0] += 4
            z_next = cur

        self._nfe_total += int(B * step_nfe[0])
        self._n_steps_total += int(B)
        self._max_nfe_step = max(self._max_nfe_step, int(step_nfe[0]))
        return z_next

    def _step_implicit_sdirk2(
        self, z: torch.Tensor, dt_col: torch.Tensor, u: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """L-stable, stiffly-accurate 2-stage SDIRK2 (Alexander 1977) using Simplified Newton
        with exact 1-line Implicit Function Theorem (IFT) backward differentiation.
        """
        B, D = z.shape
        g = self.gamma_sdirk
        g_dt = g * dt_col
        eye = torch.eye(D, device=z.device, dtype=z.dtype).unsqueeze(0)
        step_nfe = 0

        # ---- Stage 1: u1 - g*dt*f(u1, u) = z ----
        with torch.no_grad():
            z_det = z.detach()
            _, J0 = self.vf.forward_and_jac(z_det, u)
            lu1, piv1 = torch.linalg.lu_factor(eye - g_dt.unsqueeze(-1) * J0 + 1e-6 * eye)
            u1 = z_det
            iters1 = 0
            for _ in range(self.newton_iters):
                iters1 += 1
                res = u1 - g_dt * self.vf(u1, u) - z_det
                step_nfe += 1
                delta = torch.linalg.lu_solve(lu1, piv1, res.unsqueeze(-1)).squeeze(-1)
                dn = torch.linalg.norm(delta, dim=-1, keepdim=True)
                u1 = u1 - torch.clamp(10.0 / (dn + 1e-8), max=1.0) * delta
                if dn.max().item() < 1e-5:
                    break
            _, J1 = self.vf.forward_and_jac(u1, u)
            lu1_ift, piv1_ift = torch.linalg.lu_factor(
                eye - g_dt.unsqueeze(-1) * J1 + 1e-6 * eye
            )

        r1 = (z + g_dt * self.vf(u1, u)) - u1
        step_nfe += 1
        u1_diff = u1 + torch.linalg.lu_solve(lu1_ift, piv1_ift, r1.unsqueeze(-1)).squeeze(-1)

        # ---- Stage 2: u2 - g*dt*f(u2, u) = z + (1 - 2*g)*dt*f(u1, u) ----
        f1_diff = self.vf(u1_diff, u)
        step_nfe += 1
        rhs2 = z + (1.0 - 2.0 * g) * dt_col * f1_diff
        with torch.no_grad():
            rhs2_det = rhs2.detach()
            u2 = u1
            iters2 = 0
            for _ in range(self.newton_iters):
                iters2 += 1
                res = u2 - g_dt * self.vf(u2, u) - rhs2_det
                step_nfe += 1
                delta = torch.linalg.lu_solve(lu1_ift, piv1_ift, res.unsqueeze(-1)).squeeze(-1)
                dn = torch.linalg.norm(delta, dim=-1, keepdim=True)
                u2 = u2 - torch.clamp(10.0 / (dn + 1e-8), max=1.0) * delta
                if dn.max().item() < 1e-5:
                    break
            _, J2 = self.vf.forward_and_jac(u2, u)
            lu2_ift, piv2_ift = torch.linalg.lu_factor(
                eye - g_dt.unsqueeze(-1) * J2 + 1e-6 * eye
            )

        r2 = (rhs2 + g_dt * self.vf(u2, u)) - u2
        step_nfe += 1
        u2_diff = u2 + torch.linalg.lu_solve(lu2_ift, piv2_ift, r2.unsqueeze(-1)).squeeze(-1)

        self._nfe_total += int(B * step_nfe)
        self._n_steps_total += int(B)
        self._max_nfe_step = max(self._max_nfe_step, int(step_nfe))
        self._newton_iters_total += int(B * (iters1 + iters2))
        self._newton_solves += int(2 * B)
        return u2_diff

    def forward(
        self,
        x: torch.Tensor,
        timespans: torch.Tensor,
        obs_mask: Optional[torch.Tensor] = None,
        step_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        y0 = x[:, 0, : self.state_dim]
        a0 = self.aug_encoder(y0)
        z = torch.cat([y0, a0], dim=-1)  # (B, latent_dim)

        ts_list = torch.clamp(timespans, min=0.0).transpose(0, 1).contiguous().unbind(0)
        if self.forcing_dim > 0:
            u_seq = x[:, :, self.state_dim + 1 :]
            u_list = u_seq.transpose(0, 1).contiguous().unbind(0)
        else:
            u_list = None

        preds: List[torch.Tensor] = [z[:, : self.state_dim]]
        for k in range(1, T):
            dt_col = ts_list[k].unsqueeze(-1)  # (B, 1)
            u_k = u_list[k] if u_list is not None else None
            if self.solver_mode == "explicit":
                z = self._step_explicit(z, dt_col, u_k)
            else:
                z = self._step_implicit_sdirk2(z, dt_col, u_k)
            preds.append(z[:, : self.state_dim])

        self._n_trajs += int(B)
        return torch.stack(preds, dim=1)

    def forward_with_diagnostics(
        self,
        x: torch.Tensor,
        timespans: torch.Tensor,
        obs_mask: Optional[torch.Tensor] = None,
        step_mask: Optional[torch.Tensor] = None,
        retain_hidden_grads: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        out = self.forward(x, timespans, obs_mask, step_mask)
        return out, {"gates": None, "gate_deriv": None, "hiddens": [], "valid_mask": None}
