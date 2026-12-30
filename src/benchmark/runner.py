"""Locked unified training, validation-only LR selection, and evaluation harness.

This module is model-agnostic: models are passed in as a factory callable
`model_fn(spec: BenchmarkSpec) -> ContinuousSequenceModel`, so adding new models
or ablations never requires modifying this locked referee file.
"""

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

from src.benchmark.config import (
    BENCHMARKS,
    BenchmarkSpec,
    DT_DECADE_EDGES,
    FIXED_SEEDS,
    LR_TUNE_GRID,
    LR_TUNE_SEED,
)
from src.benchmark.diagnostics import run_all_diagnostics
from src.benchmark.metrics import (
    check_finite_tensor,
    compute_classification_metrics,
    compute_regression_by_decade,
    compute_regression_metrics,
)
from src.benchmark.tier1_oscillator import load_oscillator_benchmark
from src.benchmark.tier1_xor import load_xor_benchmark
from src.benchmark.tier2_physionet import load_physionet_benchmark, physionet_collate_fn
from src.benchmark.tier2_walker2d import load_walker2d_benchmark
from src.models.base import ContinuousSequenceModel


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_benchmark_datasets(benchmark_name: str) -> Tuple[BenchmarkSpec, Dict[str, object], Optional[Callable]]:
    if benchmark_name not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark: {benchmark_name}")
    spec = BENCHMARKS[benchmark_name]
    collate = None
    if benchmark_name in ("xor_standard", "xor_multiscale"):
        datasets = load_xor_benchmark(benchmark_name)
    elif benchmark_name == "oscillator_multiscale":
        datasets = load_oscillator_benchmark()
    elif benchmark_name in ("walker2d_standard", "walker2d_bursty"):
        datasets = load_walker2d_benchmark(benchmark_name)
    elif benchmark_name == "physionet2012":
        datasets = load_physionet_benchmark()
        collate = physionet_collate_fn
    else:
        raise ValueError(f"Unhandled benchmark: {benchmark_name}")
    return spec, datasets, collate


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def _make_loader(
    dataset,
    batch_size: int,
    shuffle: bool,
    collate_fn: Optional[Callable],
    seed: int,
) -> DataLoader:
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=collate_fn,
        generator=gen if shuffle else None,
        drop_last=False,
    )


def _compute_loss(
    spec: BenchmarkSpec, out: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    if spec.task_type == "binary_cls":
        if spec.class_weight != 1.0:
            w = torch.tensor([1.0, spec.class_weight], dtype=out.dtype, device=out.device)
            return nn.functional.cross_entropy(out, y.long(), weight=w)
        return nn.functional.cross_entropy(out, y.long())
    return nn.functional.mse_loss(out, y)


@torch.no_grad()
def evaluate_loader(
    model: ContinuousSequenceModel,
    spec: BenchmarkSpec,
    loader: DataLoader,
    device: torch.device,
    include_decade_breakdown: bool = False,
) -> Dict[str, object]:
    model.eval()
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    all_dts: List[np.ndarray] = []
    nan_inf_events = 0

    for batch in loader:
        x = batch["x"].to(device)
        dt = batch["dt"].to(device)
        y = batch["y"].to(device)
        obs_mask = batch.get("obs_mask")
        if obs_mask is not None:
            obs_mask = obs_mask.to(device)
        step_mask = batch.get("step_mask")
        if step_mask is not None:
            step_mask = step_mask.to(device)

        out = model(x, dt, obs_mask=obs_mask, step_mask=step_mask)
        if not check_finite_tensor(out, "eval_out"):
            nan_inf_events += 1
        all_preds.append(out.detach().cpu().numpy())
        all_targets.append(y.detach().cpu().numpy())
        if include_decade_breakdown:
            all_dts.append(dt.detach().cpu().numpy())

    preds_np = np.concatenate(all_preds, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)

    if spec.task_type == "binary_cls":
        metrics = compute_classification_metrics(preds_np, targets_np)
    else:
        metrics = compute_regression_metrics(preds_np, targets_np)
        if include_decade_breakdown and len(all_dts) > 0:
            dts_np = np.concatenate(all_dts, axis=0)
            metrics["by_decade"] = compute_regression_by_decade(
                preds_np, targets_np, dts_np, DT_DECADE_EDGES
            )

    metrics["nan_inf_events"] = nan_inf_events
    return metrics


def _is_better(spec: BenchmarkSpec, val_metrics: Dict[str, object], best_val: Optional[float]) -> bool:
    cur = val_metrics.get(spec.primary_metric)
    if cur is None or not np.isfinite(cur):
        return False
    if best_val is None or not np.isfinite(best_val):
        return True
    return (cur > best_val) if spec.higher_is_better else (cur < best_val)


def train_and_evaluate_single_seed(
    benchmark_name: str,
    model_name: str,
    model_factory: Callable[[BenchmarkSpec], ContinuousSequenceModel],
    seed: int,
    lr: Optional[float] = None,
    epochs_override: Optional[int] = None,
    run_diagnostics: bool = True,
    save_checkpoint: bool = True,
    output_dir: str = "results",
    checkpoint_dir: str = "data/checkpoints",
    device: Optional[torch.device] = None,
    datasets_cache: Optional[Tuple] = None,
) -> Dict[str, object]:
    """Train one seed, restore best validation checkpoint, evaluate test + shifts + diagnostics."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if datasets_cache is not None:
        spec, datasets, collate_fn = datasets_cache
    else:
        spec, datasets, collate_fn = load_benchmark_datasets(benchmark_name)

    seed_everything(seed)
    model = model_factory(spec).to(device)
    param_count = count_parameters(model)

    use_lr = float(lr) if lr is not None else float(spec.default_lr)
    n_epochs = int(epochs_override) if epochs_override is not None else int(spec.epochs)

    train_loader = _make_loader(datasets["train"], spec.batch_size, True, collate_fn, seed)
    val_loader = _make_loader(datasets["val"], spec.batch_size, False, collate_fn, seed)
    test_loader = _make_loader(datasets["test"], spec.batch_size, False, collate_fn, seed)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=use_lr, weight_decay=spec.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=spec.lr_decay)

    best_val_metric: Optional[float] = None
    best_epoch = -1
    best_state_dict = copy.deepcopy(model.state_dict())
    epoch_times: List[float] = []
    history: List[Dict[str, object]] = []
    train_nan_inf_events = 0

    for epoch in range(n_epochs):
        model.train()
        t0 = time.perf_counter()
        running_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            x = batch["x"].to(device)
            dt = batch["dt"].to(device)
            y = batch["y"].to(device)
            obs_mask = batch.get("obs_mask")
            if obs_mask is not None:
                obs_mask = obs_mask.to(device)
            step_mask = batch.get("step_mask")
            if step_mask is not None:
                step_mask = step_mask.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(x, dt, obs_mask=obs_mask, step_mask=step_mask)
            loss = _compute_loss(spec, out, y)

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

            running_loss += float(loss.item())
            n_batches += 1

        epoch_sec = time.perf_counter() - t0
        epoch_times.append(epoch_sec)
        scheduler.step()

        val_metrics = evaluate_loader(model, spec, val_loader, device, include_decade_breakdown=False)
        if _is_better(spec, val_metrics, best_val_metric):
            best_val_metric = float(val_metrics[spec.primary_metric])
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())

        history.append(
            {
                "epoch": epoch,
                "train_loss": running_loss / max(n_batches, 1),
                "val_primary": val_metrics.get(spec.primary_metric),
                "epoch_sec": epoch_sec,
            }
        )

    # Restore best validation weights before test evaluation
    model.load_state_dict(best_state_dict)

    if save_checkpoint:
        ckpt_dir = os.path.join(checkpoint_dir, benchmark_name, model_name)
        os.makedirs(ckpt_dir, exist_ok=True)
        torch.save(best_state_dict, os.path.join(ckpt_dir, f"seed_{seed}.pt"))

    val_final = evaluate_loader(model, spec, val_loader, device, include_decade_breakdown=False)
    test_metrics = evaluate_loader(
        model,
        spec,
        test_loader,
        device,
        include_decade_breakdown=(spec.task_type == "seq_regression"),
    )

    # Zero-shot 5x finer and 5x coarser dt-scale shift evaluation (without retraining)
    finer_loader = _make_loader(datasets["test_5x_finer"], spec.batch_size, False, collate_fn, seed)
    coarser_loader = _make_loader(datasets["test_5x_coarser"], spec.batch_size, False, collate_fn, seed)
    shift_finer = evaluate_loader(model, spec, finer_loader, device, include_decade_breakdown=False)
    shift_coarser = evaluate_loader(model, spec, coarser_loader, device, include_decade_breakdown=False)

    diagnostics = (
        run_all_diagnostics(model, spec, test_loader, device) if run_diagnostics else None
    )

    total_nan_inf = (
        train_nan_inf_events
        + int(val_final.get("nan_inf_events", 0))
        + int(test_metrics.get("nan_inf_events", 0))
        + int(shift_finer.get("nan_inf_events", 0))
        + int(shift_coarser.get("nan_inf_events", 0))
    )

    result = {
        "benchmark": benchmark_name,
        "model": model_name,
        "seed": int(seed),
        "lr": use_lr,
        "epochs": n_epochs,
        "best_epoch": int(best_epoch),
        "param_count": param_count,
        "primary_metric_name": spec.primary_metric,
        "higher_is_better": spec.higher_is_better,
        "mean_epoch_sec": float(np.mean(epoch_times)),
        "median_epoch_sec": float(np.median(epoch_times)),
        "total_train_sec": float(np.sum(epoch_times)),
        "nan_inf_events": int(total_nan_inf),
        "train_nan_inf_events": int(train_nan_inf_events),
        "val_metrics": val_final,
        "test_metrics": test_metrics,
        "zero_shot_dt_shift": {
            "5x_finer": shift_finer,
            "5x_coarser": shift_coarser,
        },
        "diagnostics": diagnostics,
        "history": history,
    }

    if output_dir is not None:
        out_path = os.path.join(output_dir, benchmark_name, model_name)
        os.makedirs(out_path, exist_ok=True)
        with open(os.path.join(out_path, f"seed_{seed}.json"), "w") as f:
            json.dump(result, f, indent=2)

    return result


def tune_lr_on_validation(
    benchmark_name: str,
    model_name: str,
    model_factory: Callable[[BenchmarkSpec], ContinuousSequenceModel],
    lr_grid: Tuple[float, ...] = LR_TUNE_GRID,
    output_dir: str = "results",
    device: Optional[torch.device] = None,
    datasets_cache: Optional[Tuple] = None,
) -> Dict[str, object]:
    """Identical validation-only LR selection protocol for every model (never touches test)."""
    if datasets_cache is not None:
        spec, datasets, collate_fn = datasets_cache
    else:
        spec, datasets, collate_fn = load_benchmark_datasets(benchmark_name)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    trials = []
    best_lr = float(lr_grid[0])
    best_val: Optional[float] = None

    for cand_lr in lr_grid:
        seed_everything(LR_TUNE_SEED)
        model = model_factory(spec).to(device)
        train_loader = _make_loader(datasets["train"], spec.batch_size, True, collate_fn, LR_TUNE_SEED)
        val_loader = _make_loader(datasets["val"], spec.batch_size, False, collate_fn, LR_TUNE_SEED)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(cand_lr), weight_decay=spec.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=spec.lr_decay)

        cand_best_val: Optional[float] = None
        nan_events = 0
        for _ in range(spec.val_tune_epochs):
            model.train()
            for batch in train_loader:
                x = batch["x"].to(device)
                dt = batch["dt"].to(device)
                y = batch["y"].to(device)
                obs_mask = batch.get("obs_mask")
                if obs_mask is not None:
                    obs_mask = obs_mask.to(device)
                step_mask = batch.get("step_mask")
                if step_mask is not None:
                    step_mask = step_mask.to(device)
                optimizer.zero_grad(set_to_none=True)
                out = model(x, dt, obs_mask=obs_mask, step_mask=step_mask)
                loss = _compute_loss(spec, out, y)
                if not check_finite_tensor(out) or not check_finite_tensor(loss):
                    nan_events += 1
                    continue
                loss.backward()
                if spec.grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), spec.grad_clip)
                optimizer.step()
            scheduler.step()
            vm = evaluate_loader(model, spec, val_loader, device)
            if _is_better(spec, vm, cand_best_val):
                cand_best_val = float(vm[spec.primary_metric])

        trials.append(
            {
                "lr": float(cand_lr),
                "best_val_primary": cand_best_val,
                "nan_inf_events": nan_events,
            }
        )
        if cand_best_val is not None and nan_events == 0:
            if best_val is None or (
                (cand_best_val > best_val) if spec.higher_is_better else (cand_best_val < best_val)
            ):
                best_val = cand_best_val
                best_lr = float(cand_lr)

    summary = {
        "benchmark": benchmark_name,
        "model": model_name,
        "tune_seed": LR_TUNE_SEED,
        "tune_epochs": spec.val_tune_epochs,
        "selected_lr": best_lr,
        "best_val_primary": best_val,
        "trials": trials,
    }
    if output_dir is not None:
        out_path = os.path.join(output_dir, benchmark_name, model_name)
        os.makedirs(out_path, exist_ok=True)
        with open(os.path.join(out_path, "lr_tuning.json"), "w") as f:
            json.dump(summary, f, indent=2)
    return summary
