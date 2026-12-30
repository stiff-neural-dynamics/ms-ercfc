"""Exact standalone 2022 CfC baseline (Hasani et al., Nature Machine Intelligence 2022).

Faithfully reproduces standalone `Cfc` / `CfcCell` (use_mixed=False, minimal=False,
no_gate=False) from https://github.com/raminmh/CfC/blob/main/torch_cfc.py with
standardized diagnostic hooks and safe padded-sequence step_mask handling.
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn

from src.benchmark.config import BenchmarkSpec
from src.models.base import ContinuousSequenceModel


class LeCun(nn.Module):
    def __init__(self):
        super().__init__()
        self.tanh = nn.Tanh()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 1.7159 * self.tanh(0.666 * x)


def _get_activation(name: str):
    if name == "silu":
        return nn.SiLU
    if name == "relu":
        return nn.ReLU
    if name == "tanh":
        return nn.Tanh
    if name == "gelu":
        return nn.GELU
    if name == "lecun":
        return LeCun
    raise ValueError(f"Unknown activation: {name}")


class CfC2022Cell(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        backbone_units: int = 128,
        backbone_layers: int = 1,
        backbone_dr: float = 0.0,
        backbone_activation: str = "silu",
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        act_cls = _get_activation(backbone_activation)

        layers: List[nn.Module] = [
            nn.Linear(input_size + hidden_size, backbone_units),
            act_cls(),
        ]
        for _ in range(1, backbone_layers):
            layers.append(nn.Linear(backbone_units, backbone_units))
            layers.append(act_cls())
            if backbone_dr > 0.0:
                layers.append(nn.Dropout(backbone_dr))
        self.backbone = nn.Sequential(*layers)

        self.tanh = nn.Tanh()
        self.sigmoid = nn.Sigmoid()
        self.ff1 = nn.Linear(backbone_units, hidden_size)
        self.ff2 = nn.Linear(backbone_units, hidden_size)
        self.time_a = nn.Linear(backbone_units, hidden_size)
        self.time_b = nn.Linear(backbone_units, hidden_size)

    def forward(
        self, inp: torch.Tensor, hx: torch.Tensor, ts: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = inp.size(0)
        ts = ts.reshape(batch_size, 1)
        x = torch.cat([inp, hx], dim=1)
        x = self.backbone(x)

        ff1 = self.tanh(self.ff1(x))
        ff2 = self.tanh(self.ff2(x))
        t_a = self.time_a(x)
        t_b = self.time_b(x)
        t_interp = self.sigmoid(t_a * ts + t_b)
        new_hidden = ff1 * (1.0 - t_interp) + t_interp * ff2
        gate_deriv = t_interp * (1.0 - t_interp)
        return new_hidden, t_interp, gate_deriv


class StandaloneCfC2022(ContinuousSequenceModel):
    def __init__(self, spec: BenchmarkSpec):
        super().__init__()
        self.spec = spec
        self.in_features = spec.in_features
        self.hidden_size = spec.hidden_size
        self.out_features = spec.out_features
        self.return_sequences = spec.return_sequences

        self.rnn_cell = CfC2022Cell(
            input_size=spec.in_features,
            hidden_size=spec.hidden_size,
            backbone_units=spec.backbone_units,
            backbone_layers=spec.backbone_layers,
            backbone_dr=spec.backbone_dr,
            backbone_activation=spec.backbone_activation,
        )
        self.fc = nn.Linear(spec.hidden_size, spec.out_features)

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
        batch_size, seq_len, true_in_features = x.shape
        h_state = torch.zeros((batch_size, self.hidden_size), device=device, dtype=x.dtype)

        if obs_mask is not None:
            forwarded_output = torch.zeros((batch_size, self.out_features), device=device, dtype=x.dtype)
            forwarded_input = torch.zeros((batch_size, true_in_features), device=device, dtype=x.dtype)
            time_since_update = torch.zeros((batch_size, true_in_features), device=device, dtype=x.dtype)

        output_sequence: List[torch.Tensor] = []
        gates_list: List[torch.Tensor] = []
        gderiv_list: List[torch.Tensor] = []
        hiddens_list: List[torch.Tensor] = []

        for t in range(seq_len):
            inputs = x[:, t]
            ts = timespans[:, t]

            if obs_mask is not None:
                m_t = obs_mask[:, t]
                if m_t.size(-1) == true_in_features:
                    forwarded_input = m_t * inputs + (1.0 - m_t) * forwarded_input
                    time_since_update = (ts.reshape(batch_size, 1) + time_since_update) * (1.0 - m_t)
                else:
                    forwarded_input = inputs
                if true_in_features * 2 < self.in_features and m_t.size(-1) == true_in_features:
                    inputs = torch.cat((forwarded_input, time_since_update, m_t), dim=1)
                else:
                    inputs = torch.cat((forwarded_input, m_t), dim=1)

            h_cand, gate_t, gderiv_t = self.rnn_cell(inputs, h_state, ts)

            if step_mask is not None and obs_mask is None:
                sm_t = step_mask[:, t].reshape(batch_size, 1)
                h_state = sm_t * h_cand + (1.0 - sm_t) * h_state
            else:
                h_state = h_cand

            if collect_diag:
                if retain_hidden_grads and h_state.requires_grad:
                    h_state.retain_grad()
                gates_list.append(gate_t)
                gderiv_list.append(gderiv_t)
                hiddens_list.append(h_state)

            if obs_mask is not None:
                cur_mask, _ = torch.max(obs_mask[:, t], dim=1)
                cur_mask = cur_mask.reshape(batch_size, 1)
                current_output = self.fc(h_state)
                forwarded_output = cur_mask * current_output + (1.0 - cur_mask) * forwarded_output

            if self.return_sequences:
                output_sequence.append(self.fc(h_state))

        if self.return_sequences:
            readout = torch.stack(output_sequence, dim=1)
        elif obs_mask is not None:
            readout = forwarded_output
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
            "hiddens": hiddens_list,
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
