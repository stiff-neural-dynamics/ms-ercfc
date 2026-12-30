"""Verify exact forward-pass equivalence of StandaloneDFACfN vs reference/torch_cfc_DFA.py."""

import importlib.util
import os
import torch

from src.benchmark.config import BENCHMARKS
from src.models.dfa_cfn import StandaloneDFACfN
from src.models.cfc_2022 import StandaloneCfC2022


def _load_ref_dfa():
    ref_path = os.path.abspath("reference/torch_cfc_DFA.py")
    spec = importlib.util.spec_from_file_location("ref_dfa_test", ref_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_dfa_cfn_exact_equivalence_seq_regression():
    ref_mod = _load_ref_dfa()
    spec = BENCHMARKS["oscillator_multiscale"]
    torch.manual_seed(0)
    wrapped = StandaloneDFACfN(spec)
    hparams = {
        "backbone_activation": spec.backbone_activation,
        "backbone_units": spec.backbone_units,
        "backbone_layers": spec.backbone_layers,
        "backbone_dr": spec.backbone_dr,
        "minimal": False,
        "no_gate": False,
    }
    ref_model = ref_mod.Cfc(
        spec.in_features,
        spec.hidden_size,
        spec.out_features,
        hparams,
        return_sequences=True,
        use_mixed=False,
    )
    # Copy exact weights from wrapped -> ref_model
    ref_model.rnn_cell.load_state_dict(wrapped.rnn_cell.state_dict())
    ref_model.fc.load_state_dict(wrapped.fc.state_dict())
    ref_model.fc2.load_state_dict(wrapped.fc2.state_dict())
    wrapped.eval()
    ref_model.eval()

    x = torch.randn(8, 16, spec.in_features)
    dt = torch.exp(torch.empty(8, 16).uniform_(-6.9, 4.6))  # [1e-3, 1e2]

    out_wrap = wrapped(x, dt)
    out_ref = ref_model(x, dt)
    max_diff = float((out_wrap - out_ref).abs().max().item())
    assert max_diff < 1e-6, f"DFA-CfN wrapper diverged from reference: max_diff={max_diff}"


def test_dfa_cfn_exact_equivalence_physionet_masked():
    ref_mod = _load_ref_dfa()
    spec = BENCHMARKS["physionet2012"]
    torch.manual_seed(1)
    wrapped = StandaloneDFACfN(spec)
    hparams = {
        "backbone_activation": spec.backbone_activation,
        "backbone_units": spec.backbone_units,
        "backbone_layers": spec.backbone_layers,
        "backbone_dr": spec.backbone_dr,
        "minimal": False,
        "no_gate": False,
    }
    ref_model = ref_mod.Cfc(
        spec.in_features,
        spec.hidden_size,
        spec.out_features,
        hparams,
        return_sequences=False,
        use_mixed=False,
    )
    ref_model.rnn_cell.load_state_dict(wrapped.rnn_cell.state_dict())
    ref_model.fc.load_state_dict(wrapped.fc.state_dict())
    wrapped.eval()
    ref_model.eval()

    x = torch.randn(6, 12, 41)
    dt = torch.rand(6, 12) * 2.0
    dt[:, 0] = 0.0
    mask = (torch.rand(6, 12, 41) > 0.7).float()

    out_wrap = wrapped(x, dt, obs_mask=mask)
    out_ref = ref_model(x, dt, mask=mask)
    max_diff = float((out_wrap - out_ref).abs().max().item())
    assert max_diff < 1e-6, f"DFA-CfN masked diverged from reference: max_diff={max_diff}"


def test_cfc_2022_diagnostics_shapes():
    spec = BENCHMARKS["xor_multiscale"]
    model = StandaloneCfC2022(spec)
    x = torch.randn(4, 16, 1)
    dt = torch.exp(torch.empty(4, 16).uniform_(-6.9, 4.6))
    sm = torch.ones(4, 16)
    sm[:, 10:] = 0.0
    out, diag = model.forward_with_diagnostics(x, dt, step_mask=sm)
    assert out.shape == (4, 2)
    assert diag["gates"].shape == (4, 16, spec.hidden_size)
    assert diag["gate_deriv"].shape == (4, 16, spec.hidden_size)
    assert len(diag["hiddens"]) == 16
