"""Phase 2 model registry (keeps Phase 1 src/models/__init__.py untouched)."""

from typing import Callable, Dict, List
import torch.nn as nn

from src.benchmark_p2.config import P2BenchmarkSpec
from src.models.cfc_2022 import StandaloneCfC2022
from src.models.dfa_cfn import StandaloneDFACfN
from src.models.ms_eicfc import StandaloneMSEICfC
from src.models.ms_ercfc import StandaloneMSERCfC
from src.models.p2_baselines import BaselineODELSTM, StiffAugmentedNODE


P2_MODEL_REGISTRY: Dict[str, Callable[[P2BenchmarkSpec], nn.Module]] = {
    # Exact Phase 1 standalone closed-form cells (unmodified)
    "cfc_2022": lambda spec: StandaloneCfC2022(spec),
    "dfa_cfn": lambda spec: StandaloneDFACfN(spec),
    "ms_eicfc": lambda spec: StandaloneMSEICfC(spec),
    # Phase 2 ODE-solver baselines (parameter-matched to <= 1.05x DFA-CfN)
    "ode_lstm": lambda spec: BaselineODELSTM(spec, hidden_size=76),
    "node_explicit": lambda spec: StiffAugmentedNODE(
        spec,
        solver_mode="explicit",
        latent_dim=max(12, spec.state_dim + 4),
        mlp_width=112,
    ),
    "node_implicit": lambda spec: StiffAugmentedNODE(
        spec,
        solver_mode="implicit",
        latent_dim=max(12, spec.state_dim + 4),
        mlp_width=112,
    ),
    # Unified Phase 1 + Phase 2 standalone closed-form cell
    "ms_ercfc": lambda spec: StandaloneMSERCfC(spec),
    # Four strictly decoupled Phase 2 component ablations
    "ms_ercfc_no_radau": lambda spec: StandaloneMSERCfC(spec, use_radau_resolvent=False),
    "ms_ercfc_no_input_gate": lambda spec: StandaloneMSERCfC(
        spec, use_input_gated_impulse=False
    ),
    "ms_ercfc_no_qssa": lambda spec: StandaloneMSERCfC(spec, use_qssa_corrector=False),
    "ms_ercfc_no_wide_spec": lambda spec: StandaloneMSERCfC(spec, use_wide_spectrum=False),
}


def register_p2_model(
    name: str, factory: Callable[[P2BenchmarkSpec], nn.Module]
) -> None:
    P2_MODEL_REGISTRY[name] = factory


def get_p2_model_factory(name: str) -> Callable[[P2BenchmarkSpec], nn.Module]:
    if name not in P2_MODEL_REGISTRY:
        raise ValueError(
            f"Unknown Phase 2 model '{name}'. Available: {list(P2_MODEL_REGISTRY.keys())}"
        )
    return P2_MODEL_REGISTRY[name]


def list_p2_models() -> List[str]:
    return list(P2_MODEL_REGISTRY.keys())
