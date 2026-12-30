"""Model registry for baselines, proposed MS-EICfC cell, and component ablations."""

from typing import Callable, Dict, List

from src.benchmark.config import BenchmarkSpec
from src.models.base import ContinuousSequenceModel
from src.models.cfc_2022 import StandaloneCfC2022
from src.models.dfa_cfn import StandaloneDFACfN
from src.models.ms_eicfc import StandaloneMSEICfC

MODEL_REGISTRY: Dict[str, Callable[[BenchmarkSpec], ContinuousSequenceModel]] = {
    "cfc_2022": lambda spec: StandaloneCfC2022(spec),
    "dfa_cfn": lambda spec: StandaloneDFACfN(spec),
    "ms_eicfc": lambda spec: StandaloneMSEICfC(spec),
    # Systematic component ablations
    "ms_eicfc_no_foh": lambda spec: StandaloneMSEICfC(spec, use_foh=False),
    "ms_eicfc_no_rot": lambda spec: StandaloneMSEICfC(spec, use_rotation=False),
    "ms_eicfc_no_haar": lambda spec: StandaloneMSEICfC(spec, use_haar_init=False),
    "ms_eicfc_no_laplace": lambda spec: StandaloneMSEICfC(spec, use_laplace_probe=False),
    "ms_eicfc_no_impulse": lambda spec: StandaloneMSEICfC(spec, use_impulse=False),
}


def register_model(
    name: str, factory: Callable[[BenchmarkSpec], ContinuousSequenceModel]
) -> None:
    MODEL_REGISTRY[name] = factory


def get_model_factory(name: str) -> Callable[[BenchmarkSpec], ContinuousSequenceModel]:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name]


def list_models() -> List[str]:
    return list(MODEL_REGISTRY.keys())
