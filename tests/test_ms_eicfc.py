"""Mathematical, stability, and parameter-parity unit tests for MS-EICfC."""

import math
import torch

from src.benchmark.config import BENCHMARK_ORDER, BENCHMARKS, MAX_PARAM_RATIO
from src.benchmark.runner import count_parameters
from src.models import get_model_factory
from src.models.ms_eicfc import MSEICfCCell, StandaloneMSEICfC, phi1_neg


def test_parameter_parity_all_benchmarks():
    for bname in BENCHMARK_ORDER:
        spec = BENCHMARKS[bname]
        p_dfa = count_parameters(get_model_factory("dfa_cfn")(spec))
        p_new = count_parameters(get_model_factory("ms_eicfc")(spec))
        ratio = p_new / p_dfa
        assert ratio <= MAX_PARAM_RATIO, (
            f"Parameter parity violated on {bname}: ms_eicfc={p_new}, dfa_cfn={p_dfa}, ratio={ratio:.4f}"
        )


def test_phi1_exact_and_smooth_at_zero():
    a = torch.tensor([0.0, 1e-8, 1e-4, 1e-3, 1e-1, 1.0, 10.0, 1e4], requires_grad=True)
    y = phi1_neg(a)
    assert torch.isfinite(y).all()
    assert abs(y[0].item() - 1.0) < 1e-7
    assert abs(y[5].item() - (1.0 - math.exp(-1.0))) < 1e-6
    y.sum().backward()
    assert torch.isfinite(a.grad).all()
    # Exact derivative of phi_1(-a) at a=0 is -1/2
    assert abs(a.grad[0].item() - (-0.5)) < 1e-5


def test_zero_step_identity_and_lyapunov_bound():
    torch.manual_seed(0)
    cell = MSEICfCCell(input_size=3, hidden_size=32, use_impulse=False)
    cell.eval()
    x = torch.randn(4, 3)
    h0 = torch.tanh(torch.randn(4, 32))  # strictly inside invariant ball ||(u,v)||_2 <= sqrt(2)

    # Exact identity continuity as dt -> 0+
    h_zero, _, _ = cell(x, h0, torch.zeros(4))
    assert (h_zero - h0).abs().max().item() < 1e-6

    # Unconditional Lyapunov boundedness over extreme dt = 1e6 and long rollouts
    h = h0
    for dt_val in [1e-6, 1e-3, 1e0, 1e2, 1e6]:
        h, g, gd = cell(torch.randn(4, 3) * 10.0, h, torch.full((4,), dt_val))
        assert torch.isfinite(h).all()
        assert torch.isfinite(g).all()
        assert torch.isfinite(gd).all()
        u, v = h[:, 0::2], h[:, 1::2]
        pair_norms = torch.sqrt(u ** 2 + v ** 2)
        assert pair_norms.max().item() <= math.sqrt(2.0) + 1e-5


def test_semigroup_composition_consistency():
    """Verify exact autonomous semigroup law Phi_{dt1 + dt2}(h) == Phi_{dt2}(Phi_{dt1}(h))."""
    torch.manual_seed(123)
    cell = MSEICfCCell(input_size=3, hidden_size=32, use_impulse=False)
    # Zero forcing heads so the cell evolves purely under the homogeneous propagator exp((-gamma + i*omega)*dt)
    with torch.no_grad():
        cell.head_g12.weight.zero_()
        cell.head_g12.bias.zero_()
    cell.eval()

    x = torch.zeros(4, 3)
    h0 = torch.tanh(torch.randn(4, 32))
    dt1 = torch.tensor([0.003, 0.25, 4.7, 35.0])
    dt2 = torch.tensor([0.007, 1.75, 12.3, 65.0])

    h_mid, _, _ = cell(x, h0, dt1)
    h_two_step, _, _ = cell(x, h_mid, dt2)
    h_one_step, _, _ = cell(x, h0, dt1 + dt2)
    assert (h_two_step - h_one_step).abs().max().item() < 1e-5


def test_forward_backward_finite_all_extreme_dts():
    spec = BENCHMARKS["oscillator_multiscale"]
    model = StandaloneMSEICfC(spec)
    for dt_val in [0.0, 1e-6, 1e-3, 1e-1, 1.0, 1e2, 1e4]:
        model.zero_grad(set_to_none=True)
        x = torch.randn(4, 10, spec.in_features)
        dt = torch.full((4, 10), dt_val)
        out, diag = model.forward_with_diagnostics(x, dt, retain_hidden_grads=True)
        loss = out.pow(2).mean()
        loss.backward()
        assert torch.isfinite(out).all(), f"Non-finite output at dt={dt_val}"
        assert torch.isfinite(loss).all(), f"Non-finite loss at dt={dt_val}"
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name} at dt={dt_val}"
