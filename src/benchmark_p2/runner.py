"""Locked Phase 2 model-agnostic training, validation-only LR tuning, and evaluation harness."""

import copy
import json
import os
import random
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.benchmark_p2.config import (
    P2_BENCHMARKS,
    P2_FIXED_SEEDS,
    P2_LR_TUNE_GRID,
    P2_LR_TUNE_SEED,
    P2BenchmarkSpec,
)
from src.benchmark_p2.dataset import StiffRolloutDataset
from src.benchmark_p2.diagnostics import run_p2_diagnostics
from src.benchmark_p2.metrics import (
    check_finite_tensor,
    compute_hh_spike_metrics,
    compute_per_species_nrmse,
    compute_rober_metrics,
    compute_vdp_jump_metrics,
)
from src.benchmark_p2.tier3_hh import load_hh_benchmark
from src.benchmark_p2.tier3_pollu import load_pollu_benchmark
from src.benchmark_p2.tier3_rober import load_rober_benchmark
from src.benchmark_p2.tier3_vdp import load_vdp_benchmark


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def load_p2_benchmark(
    benchmark_name: str,
) -> Tuple[P2BenchmarkSpec, Dict[str, StiffRolloutDataset]]:
    if benchmark_name not in P2_BENCHMARKS:
        raise ValueError(f"Unknown Phase 2 benchmark: {benchmark_name}")
    spec = P2_BENCHMARKS[benchmark_name]
    if benchmark_name == "vdp_stiff":
        splits = load_vdp_benchmark()
    elif benchmark_name == "rober_stiff":
        splits = load_rober_benchmark()
    elif benchmark_name == "pollu_stiff":
        splits = load_pollu_benchmark()
    elif benchmark_name == "hh_stiff_forced":
        splits = load_hh_benchmark()
    else:
        raise ValueError(f"Unhandled benchmark: {benchmark_name}")
    return spec, splits


def _make_loader(
    dataset: StiffRolloutDataset,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=gen if shuffle else None,
        drop_last=False,
    )


def _compute_p2_loss(out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # Equal per-species MSE on normalized targets (supervises k=0 IC encoding + k>=1 rollout)
    return nn.functional.mse_loss(out, y)


@torch.no_grad()
def evaluate_p2_split(
    model: nn.Module,
    spec: P2BenchmarkSpec,
    dataset: StiffRolloutDataset,
    device: torch.device,
    batch_size: Optional[int] = None,
) -> Tuple[Dict[str, object], np.ndarray]:
    model.eval()
    if hasattr(model, "reset_solver_stats"):
        model.reset_solver_stats()
    bs = batch_size or spec.batch_size
    loader = _make_loader(dataset, bs, shuffle=False, seed=0)

    preds_list: List[np.ndarray] = []
    nan_inf_events = 0
    for batch in loader:
        x = batch["x"].to(device)
        dt = batch["dt"].to(device)
        out = model(x, dt)
        if not check_finite_tensor(out):
            nan_inf_events += 1
        preds_list.append(out.detach().cpu().numpy())

    preds_norm = np.concatenate(preds_list, axis=0)
    preds_phys = dataset.denormalize(preds_norm)

    if spec.name == "rober_stiff":
        metrics = compute_rober_metrics(preds_phys, dataset.y_raw, rollout_start=1)
    else:
        metrics = compute_per_species_nrmse(preds_phys, dataset.y_raw, rollout_start=1)

    if spec.name == "vdp_stiff":
        metrics.update(compute_vdp_jump_metrics(preds_phys, dataset.y_raw, dataset.t))
    elif spec.name == "hh_stiff_forced":
        metrics.update(compute_hh_spike_metrics(preds_phys, dataset.y_raw, dataset.t))

    metrics["nan_inf_events"] = nan_inf_events
    if hasattr(model, "get_solver_stats"):
        metrics["solver_stats"] = model.get_solver_stats()
    return metrics, preds_phys


def _is_better(val_metrics: Dict[str, object], best_val: Optional[float]) -> bool:
    cur = val_metrics.get("nrmse")
    if cur is None or not np.isfinite(cur):
        return False
    if best_val is None or not np.isfinite(best_val):
        return True
    return float(cur) < float(best_val)


def tune_p2_learning_rate(
    benchmark_name: str,
    model_name: str,
    model_factory: Callable[[P2BenchmarkSpec], nn.Module],
    lr_grid: Tuple[float, ...] = P2_LR_TUNE_GRID,
    output_dir: str = "results_p2",
    device: Optional[torch.device] = None,
    datasets_cache: Optional[Tuple[P2BenchmarkSpec, Dict[str, StiffRolloutDataset]]] = None,
) -> Dict[str, object]:
    """Validation-only learning-rate selection on fixed seed 42 (identical budget for all models)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec, splits = datasets_cache if datasets_cache is not None else load_p2_benchmark(benchmark_name)

    trials: List[Dict[str, object]] = []
    best_lr = float(lr_grid[0])
    best_val = float("inf")

    for lr in lr_grid:
        seed_everything(P2_LR_TUNE_SEED)
        model = model_factory(spec).to(device)
        train_loader = _make_loader(splits["train"], spec.batch_size, True, P2_LR_TUNE_SEED)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(lr), weight_decay=spec.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=spec.lr_decay)

        trial_best = float("inf")
        nans = 0
        for _ in range(spec.val_tune_epochs):
            model.train()
            for batch in train_loader:
                x = batch["x"].to(device)
                dt = batch["dt"].to(device)
                y = batch["y"].to(device)
                optimizer.zero_grad(set_to_none=True)
                out = model(x, dt)
                loss = _compute_p2_loss(out, y)
                if not check_finite_tensor(out) or not check_finite_tensor(loss):
                    nans += 1
                    continue
                loss.backward()
                grad_ok = True
                for p in model.parameters():
                    if p.grad is not None and not check_finite_tensor(p.grad):
                        grad_ok = False
                        break
                if not grad_ok:
                    nans += 1
                    optimizer.zero_grad(set_to_none=True)
                    continue
                if spec.grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), spec.grad_clip)
                optimizer.step()
            scheduler.step()
            val_m, _ = evaluate_p2_split(model, spec, splits["val"], device)
            v = float(val_m["nrmse"]) if np.isfinite(val_m["nrmse"]) else float("inf")
            if v < trial_best:
                trial_best = v

        trials.append({"lr": float(lr), "best_val_nrmse": trial_best, "nan_inf_events": nans})
        if trial_best < best_val:
            best_val = trial_best
            best_lr = float(lr)

    out_dir = os.path.join(output_dir, benchmark_name, model_name)
    os.makedirs(out_dir, exist_ok=True)
    record = {
        "benchmark": benchmark_name,
        "model": model_name,
        "tune_seed": P2_LR_TUNE_SEED,
        "val_tune_epochs": spec.val_tune_epochs,
        "selected_lr": best_lr,
        "best_val_nrmse": best_val,
        "trials": trials,
    }
    with open(os.path.join(out_dir, "lr_tune.json"), "w") as f:
        json.dump(record, f, indent=2)
    return record


def train_and_evaluate_p2_seed(
    benchmark_name: str,
    model_name: str,
    model_factory: Callable[[P2BenchmarkSpec], nn.Module],
    seed: int,
    lr: Optional[float] = None,
    epochs_override: Optional[int] = None,
    run_diagnostics: bool = True,
    save_checkpoint: bool = True,
    output_dir: str = "results_p2",
    checkpoint_dir: str = "data/checkpoints_p2",
    device: Optional[torch.device] = None,
    datasets_cache: Optional[Tuple[P2BenchmarkSpec, Dict[str, StiffRolloutDataset]]] = None,
) -> Dict[str, object]:
    """Train one seed on a Tier 3 benchmark, restore best val checkpoint, evaluate all test/stress splits."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    spec, splits = datasets_cache if datasets_cache is not None else load_p2_benchmark(benchmark_name)
    seed_everything(seed)
    model = model_factory(spec).to(device)
    param_count = count_parameters(model)

    use_lr = float(lr) if lr is not None else float(spec.default_lr)
    n_epochs = int(epochs_override) if epochs_override is not None else int(spec.epochs)

    train_loader = _make_loader(splits["train"], spec.batch_size, True, seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=use_lr, weight_decay=spec.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=spec.lr_decay)

    best_val_metric: Optional[float] = None
    best_epoch = -1
    best_state_dict = copy.deepcopy(model.state_dict())
    epoch_times: List[float] = []
    train_nan_inf_events = 0

    for epoch in range(n_epochs):
        model.train()
        t0 = time.perf_counter()
        for batch in train_loader:
            x = batch["x"].to(device)
            dt = batch["dt"].to(device)
            y = batch["y"].to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(x, dt)
            loss = _compute_p2_loss(out, y)

            if not check_finite_tensor(out) or not check_finite_tensor(loss):
                train_nan_inf_events += 1
                continue

            loss.backward()
            grad_ok = True
            for p in model.parameters():
                if p.grad is not None and not check_finite_tensor(p.grad):
                    grad_ok = False
                    break
            if not grad_ok:
                train_nan_inf_events += 1
                optimizer.zero_grad(set_to_none=True)
                continue

            if spec.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), spec.grad_clip)
            optimizer.step()

        epoch_times.append(time.perf_counter() - t0)
        scheduler.step()

        # Evaluate validation every epoch on small val sets
        val_m, _ = evaluate_p2_split(model, spec, splits["val"], device)
        if _is_better(val_m, best_val_metric):
            best_val_metric = float(val_m["nrmse"])
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state_dict)

    # Evaluate primary test split and all stress/shift splits
    val_metrics, _ = evaluate_p2_split(model, spec, splits["val"], device)
    test_metrics, test_preds_phys = evaluate_p2_split(model, spec, splits["test"], device)

    stress_metrics: Dict[str, Dict[str, object]] = {}
    for split_name, ds in splits.items():
        if split_name in ("train", "val", "test"):
            continue
        sm, _ = evaluate_p2_split(model, spec, ds, device)
        stress_metrics[split_name] = sm

    eval_nan_inf = int(val_metrics.get("nan_inf_events", 0)) + int(
        test_metrics.get("nan_inf_events", 0)
    )
    for sm in stress_metrics.values():
        eval_nan_inf += int(sm.get("nan_inf_events", 0))

    diag = (
        run_p2_diagnostics(model, spec, splits["test"], test_preds_phys, device)
        if run_diagnostics
        else None
    )

    if save_checkpoint:
        ckpt_dir = os.path.join(checkpoint_dir, benchmark_name, model_name)
        os.makedirs(ckpt_dir, exist_ok=True)
        torch.save(
            {"state_dict": best_state_dict, "seed": seed, "lr": use_lr, "best_epoch": best_epoch},
            os.path.join(ckpt_dir, f"seed_{seed}.pt"),
        )

    result = {
        "benchmark": benchmark_name,
        "model": model_name,
        "seed": seed,
        "lr": use_lr,
        "epochs": n_epochs,
        "best_epoch": best_epoch,
        "param_count": param_count,
        "mean_epoch_sec": float(np.mean(epoch_times)),
        "median_epoch_sec": float(np.median(epoch_times)),
        "total_train_sec": float(np.sum(epoch_times)),
        "nan_inf_events": int(train_nan_inf_events + eval_nan_inf),
        "train_nan_inf_events": int(train_nan_inf_events),
        "eval_nan_inf_events": int(eval_nan_inf),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "stress_metrics": stress_metrics,
        "diagnostics": diag,
    }

    out_dir = os.path.join(output_dir, benchmark_name, model_name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"seed_{seed}.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result
