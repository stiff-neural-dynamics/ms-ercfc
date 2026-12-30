"""Exact standalone DFA-CfN primary SOTA baseline (Liang et al., IEEE TNNLS 2026).

Thin wrapper around `reference/torch_cfc_DFA.py` (`CfcCell` / `Cfc`, `use_mixed=False`)
that preserves 100% of the mathematical forward-pass equations verbatim while fixing
only purely mechanical runtime issues (hardcoded batch_size=64 CPU accumulator,
batch_size=1 squeeze, padded-sequence step_mask freezing) and exposing standardized
mechanistic diagnostic hooks.
"""

import importlib.util
import os
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn

from src.benchmark.config import BenchmarkSpec
from src.models.base import ContinuousSequenceModel


def _load_reference_dfa_module():
    ref_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "reference", "torch_cfc_DFA.py")
    )
    spec = importlib.util.spec_from_file_location("reference_torch_cfc_DFA", ref_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_REF_DFA = _load_reference_dfa_module()


class StandaloneDFACfN(ContinuousSequenceModel):
    """Standalone DFA-CfN using the exact CfcCell from reference/torch_cfc_DFA.py."""

    def __init__(self, spec: BenchmarkSpec):
        super().__init__()
        self.spec = spec
        self.in_features = spec.in_features
        self.hidden_size = spec.hidden_size
        self.out_features = spec.out_features
        self.return_sequences = spec.return_sequences

        hparams = {
            "backbone_activation": spec.backbone_activation,
            "backbone_units": spec.backbone_units,
            "backbone_layers": spec.backbone_layers,
            "backbone_dr": spec.backbone_dr,
            "minimal": False,
            "no_gate": False,
        }
        # Instantiate the exact reference cell unmodified
        self.rnn_cell = _REF_DFA.CfcCell(spec.in_features, spec.hidden_size, hparams)
        self.fc = nn.Linear(spec.hidden_size, spec.out_features)
        # Preserve exact fc2 readout head used by reference Cfc when return_sequences=True
        if self.return_sequences:
            self.fc2 = nn.Linear(spec.hidden_size, spec.out_features)
        else:
            self.fc2 = None

    def _cell_step_exact(
        self,
        inp: torch.Tensor,
        hx: torch.Tensor,
        ts: torch.Tensor,
        acc_sum: torch.Tensor,
        sm_t: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact forward equations of reference/torch_cfc_DFA.py CfcCell (lines 177-214)."""
        cell = self.rnn_cell
        batch_size = inp.size(0)
        ts_col = ts.reshape(batch_size, 1)
        ts_new = 1.0 / ts_col
        w_ts = torch.where(
            ts_new > 0,
            torch.exp(ts_new * (1.0 - 2.0 * torch.log(ts_new))),
            torch.zeros_like(ts_new),
        )

        x = torch.cat([inp, hx], dim=1)
        x = cell.backbone(x)

        ff1 = cell.tanh(cell.ff1(x))
        ff2 = cell.tanh(cell.ff2(x))
        t_a = cell.time_a(x)
        t_b = cell.time_b(x)
        t_sum = t_a * w_ts + t_b

        if sm_t is not None:
            new_sum = acc_sum + sm_t * t_sum
        else:
            new_sum = acc_sum + t_sum

        t_interp = cell.sigmoid(new_sum)
        new_hidden = ff1 * (1.0 - t_interp) + t_interp * ff2
        if sm_t is not None:
            new_hidden = sm_t * new_hidden + (1.0 - sm_t) * hx

        gate_deriv = t_interp * (1.0 - t_interp)
        return new_hidden, new_sum, t_sum, t_interp, gate_deriv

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
        acc_sum = torch.zeros((batch_size, self.hidden_size), device=device, dtype=x.dtype)

        if obs_mask is not None:
            forwarded_output = torch.zeros((batch_size, self.out_features), device=device, dtype=x.dtype)
            forwarded_input = torch.zeros((batch_size, true_in_features), device=device, dtype=x.dtype)
            time_since_update = torch.zeros((batch_size, true_in_features), device=device, dtype=x.dtype)

        output_sequence: List[torch.Tensor] = []
        inte_memory: List[torch.Tensor] = []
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

            sm_t = (
                step_mask[:, t].reshape(batch_size, 1)
                if (step_mask is not None and obs_mask is None)
                else None
            )
            h_state, acc_sum, t_sum, gate_t, gderiv_t = self._cell_step_exact(
                inputs, h_state, ts, acc_sum, sm_t=sm_t
            )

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
                inte_memory.append(t_sum)

        if self.return_sequences:
            readout = torch.stack(output_sequence, dim=1)
            inte = torch.stack(inte_memory, dim=1)
            assert self.fc2 is not None
            readout = readout + self.fc2(inte)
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
