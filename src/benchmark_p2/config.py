"""Locked Phase 2 (Tier 3) stiff dynamical systems benchmark configuration.

This file is part of the locked Phase 2 referee harness. Do not modify after
results_p2/referee_lock_p2.json is generated.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

P2_FIXED_SEEDS: Tuple[int, ...] = (42, 137, 256, 1024, 2025)

# Strict parity constraints relative to matched standalone DFA-CfN baseline
P2_MAX_PARAM_RATIO: float = 1.05
P2_MAX_RUNTIME_RATIO: float = 1.25

# Shared validation-only learning-rate tuning grid (identical effort for every model)
P2_LR_TUNE_GRID: Tuple[float, ...] = (1e-3, 3e-3, 1e-2)
P2_LR_TUNE_SEED: int = P2_FIXED_SEEDS[0]

# Extended multi-decade dt edges spanning micro-scales (1e-5) to macro-scales (1e4)
P2_DT_DECADE_EDGES: Tuple[Tuple[str, float, float], ...] = (
    ("<=1e-4", 0.0, 3.16227766e-4),
    ("1e-3", 3.16227766e-4, 3.16227766e-3),
    ("1e-2", 3.16227766e-3, 3.16227766e-2),
    ("1e-1", 3.16227766e-2, 3.16227766e-1),
    ("1e0", 3.16227766e-1, 3.16227766e0),
    ("1e1", 3.16227766e0, 3.16227766e1),
    ("1e2", 3.16227766e1, 3.16227766e2),
    (">=1e3", 3.16227766e2, float("inf")),
)


@dataclass(frozen=True)
class P2BenchmarkSpec:
    name: str
    tier: int
    task_type: str  # "stiff_rollout" | "stiff_forced"
    primary_metric: str  # "nrmse"
    higher_is_better: bool
    state_dim: int
    forcing_dim: int
    in_features: int
    out_features: int
    return_sequences: bool
    use_mask_forwarding: bool
    hidden_size: int
    backbone_units: int
    backbone_layers: int
    backbone_dr: float
    backbone_activation: str
    batch_size: int
    epochs: int
    weight_decay: float
    grad_clip: float
    default_lr: float
    lr_decay: float
    val_tune_epochs: int
    # Compatible field for Phase 1 model constructors
    class_weight: float = 1.0


P2_BENCHMARKS: Dict[str, P2BenchmarkSpec] = {
    "vdp_stiff": P2BenchmarkSpec(
        name="vdp_stiff",
        tier=3,
        task_type="stiff_rollout",
        primary_metric="nrmse",
        higher_is_better=False,
        state_dim=2,
        forcing_dim=0,
        in_features=3,  # [y0_norm (2), ic_flag (1)]
        out_features=2,
        return_sequences=True,
        use_mask_forwarding=False,
        hidden_size=64,
        backbone_units=128,
        backbone_layers=1,
        backbone_dr=0.0,
        backbone_activation="silu",
        batch_size=64,
        epochs=120,
        weight_decay=1e-5,
        grad_clip=1.0,
        default_lr=3e-3,
        lr_decay=0.985,
        val_tune_epochs=35,
    ),
    "rober_stiff": P2BenchmarkSpec(
        name="rober_stiff",
        tier=3,
        task_type="stiff_rollout",
        primary_metric="nrmse",
        higher_is_better=False,
        state_dim=3,
        forcing_dim=0,
        in_features=4,  # [y0_norm (3), ic_flag (1)]
        out_features=3,
        return_sequences=True,
        use_mask_forwarding=False,
        hidden_size=64,
        backbone_units=128,
        backbone_layers=1,
        backbone_dr=0.0,
        backbone_activation="silu",
        batch_size=64,
        epochs=140,
        weight_decay=1e-5,
        grad_clip=1.0,
        default_lr=3e-3,
        lr_decay=0.985,
        val_tune_epochs=40,
    ),
    "pollu_stiff": P2BenchmarkSpec(
        name="pollu_stiff",
        tier=3,
        task_type="stiff_rollout",
        primary_metric="nrmse",
        higher_is_better=False,
        state_dim=20,
        forcing_dim=0,
        in_features=21,  # [y0_norm (20), ic_flag (1)]
        out_features=20,
        return_sequences=True,
        use_mask_forwarding=False,
        hidden_size=64,
        backbone_units=128,
        backbone_layers=1,
        backbone_dr=0.0,
        backbone_activation="silu",
        batch_size=64,
        epochs=140,
        weight_decay=1e-5,
        grad_clip=1.0,
        default_lr=3e-3,
        lr_decay=0.985,
        val_tune_epochs=40,
    ),
    "hh_stiff_forced": P2BenchmarkSpec(
        name="hh_stiff_forced",
        tier=3,
        task_type="stiff_forced",
        primary_metric="nrmse",
        higher_is_better=False,
        state_dim=4,
        forcing_dim=1,
        in_features=6,  # [y0_norm (4), ic_flag (1), I_ext_norm (1)]
        out_features=4,
        return_sequences=True,
        use_mask_forwarding=False,
        hidden_size=64,
        backbone_units=128,
        backbone_layers=1,
        backbone_dr=0.0,
        backbone_activation="silu",
        batch_size=64,
        epochs=120,
        weight_decay=1e-5,
        grad_clip=1.0,
        default_lr=3e-3,
        lr_decay=0.985,
        val_tune_epochs=35,
    ),
}

P2_BENCHMARK_ORDER: List[str] = [
    "vdp_stiff",
    "rober_stiff",
    "pollu_stiff",
    "hh_stiff_forced",
]
