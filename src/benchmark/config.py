"""Locked benchmark configuration, fixed seeds, training budgets, and parity limits.

This file is part of the locked referee harness. Do not modify after
results/referee_lock.json is generated.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

FIXED_SEEDS: Tuple[int, ...] = (42, 137, 256, 1024, 2025)

# Strict parity constraints relative to matched standalone DFA-CfN baseline
MAX_PARAM_RATIO: float = 1.05
MAX_RUNTIME_RATIO: float = 1.25

# Shared validation-only learning-rate tuning grid (identical effort for every model)
LR_TUNE_GRID: Tuple[float, ...] = (1e-3, 3e-3, 1e-2)
LR_TUNE_SEED: int = FIXED_SEEDS[0]

# Six log-centered dt decades for mandatory mechanistic diagnostics
DT_DECADE_EDGES: Tuple[Tuple[str, float, float], ...] = (
    ("1e-3", 0.0, 3.16227766e-3),
    ("1e-2", 3.16227766e-3, 3.16227766e-2),
    ("1e-1", 3.16227766e-2, 3.16227766e-1),
    ("1e0", 3.16227766e-1, 3.16227766e0),
    ("1e1", 3.16227766e0, 3.16227766e1),
    ("1e2", 3.16227766e1, float("inf")),
)
PROBE_DT_DECADES: Tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    tier: int
    task_type: str  # "binary_cls" | "seq_regression"
    primary_metric: str  # "accuracy" | "mse" | "roc_auc"
    higher_is_better: bool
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
    class_weight: float  # >1.0 for imbalanced binary classification
    default_lr: float
    lr_decay: float
    val_tune_epochs: int


BENCHMARKS: Dict[str, BenchmarkSpec] = {
    "xor_standard": BenchmarkSpec(
        name="xor_standard",
        tier=1,
        task_type="binary_cls",
        primary_metric="accuracy",
        higher_is_better=True,
        in_features=1,
        out_features=2,
        return_sequences=False,
        use_mask_forwarding=False,
        hidden_size=64,
        backbone_units=128,
        backbone_layers=1,
        backbone_dr=0.0,
        backbone_activation="silu",
        batch_size=128,
        epochs=50,
        weight_decay=1e-5,
        grad_clip=1.0,
        class_weight=1.0,
        default_lr=3e-3,
        lr_decay=0.97,
        val_tune_epochs=20,
    ),
    "xor_multiscale": BenchmarkSpec(
        name="xor_multiscale",
        tier=1,
        task_type="binary_cls",
        primary_metric="accuracy",
        higher_is_better=True,
        in_features=1,
        out_features=2,
        return_sequences=False,
        use_mask_forwarding=False,
        hidden_size=64,
        backbone_units=128,
        backbone_layers=1,
        backbone_dr=0.0,
        backbone_activation="silu",
        batch_size=128,
        epochs=50,
        weight_decay=1e-5,
        grad_clip=1.0,
        class_weight=1.0,
        default_lr=3e-3,
        lr_decay=0.97,
        val_tune_epochs=20,
    ),
    "oscillator_multiscale": BenchmarkSpec(
        name="oscillator_multiscale",
        tier=1,
        task_type="seq_regression",
        primary_metric="mse",
        higher_is_better=False,
        in_features=3,
        out_features=3,
        return_sequences=True,
        use_mask_forwarding=False,
        hidden_size=64,
        backbone_units=128,
        backbone_layers=1,
        backbone_dr=0.0,
        backbone_activation="silu",
        batch_size=128,
        epochs=60,
        weight_decay=1e-5,
        grad_clip=1.0,
        class_weight=1.0,
        default_lr=3e-3,
        lr_decay=0.97,
        val_tune_epochs=20,
    ),
    "walker2d_standard": BenchmarkSpec(
        name="walker2d_standard",
        tier=2,
        task_type="seq_regression",
        primary_metric="mse",
        higher_is_better=False,
        in_features=17,
        out_features=17,
        return_sequences=True,
        use_mask_forwarding=False,
        hidden_size=64,
        backbone_units=128,
        backbone_layers=1,
        backbone_dr=0.1,
        backbone_activation="silu",
        batch_size=256,
        epochs=50,
        weight_decay=1e-6,
        grad_clip=1.0,
        class_weight=1.0,
        default_lr=5e-3,
        lr_decay=0.95,
        val_tune_epochs=20,
    ),
    "walker2d_bursty": BenchmarkSpec(
        name="walker2d_bursty",
        tier=2,
        task_type="seq_regression",
        primary_metric="mse",
        higher_is_better=False,
        in_features=17,
        out_features=17,
        return_sequences=True,
        use_mask_forwarding=False,
        hidden_size=64,
        backbone_units=128,
        backbone_layers=1,
        backbone_dr=0.1,
        backbone_activation="silu",
        batch_size=128,
        epochs=60,
        weight_decay=1e-6,
        grad_clip=1.0,
        class_weight=1.0,
        default_lr=5e-3,
        lr_decay=0.96,
        val_tune_epochs=20,
    ),
    "physionet2012": BenchmarkSpec(
        name="physionet2012",
        tier=2,
        task_type="binary_cls",
        primary_metric="roc_auc",
        higher_is_better=True,
        in_features=41 * 2,  # forward-filled values + binary observation mask
        out_features=2,
        return_sequences=False,
        use_mask_forwarding=True,
        hidden_size=64,
        backbone_units=128,
        backbone_layers=2,
        backbone_dr=0.2,
        backbone_activation="silu",
        batch_size=128,
        epochs=45,
        weight_decay=1e-5,
        grad_clip=1.0,
        class_weight=6.0,
        default_lr=2e-3,
        lr_decay=0.94,
        val_tune_epochs=20,
    ),
}

BENCHMARK_ORDER: List[str] = [
    "xor_standard",
    "xor_multiscale",
    "oscillator_multiscale",
    "walker2d_standard",
    "walker2d_bursty",
    "physionet2012",
]
