"""CLI experiment runner with parallel per-LR validation tuning and multi-core seed waves."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from src.benchmark.config import BENCHMARK_ORDER, BENCHMARKS, FIXED_SEEDS, LR_TUNE_GRID, LR_TUNE_SEED
from src.benchmark.runner import (
    load_benchmark_datasets,
    train_and_evaluate_single_seed,
    tune_lr_on_validation,
)
from src.models import get_model_factory


def _worker_run_seed(args_tuple: Tuple) -> Dict[str, object]:
    benchmark_name, model_name, seed, lr, output_dir, checkpoint_dir, n_threads = args_tuple
    torch.set_num_threads(n_threads)
    factory = get_model_factory(model_name)
    return train_and_evaluate_single_seed(
        benchmark_name=benchmark_name,
        model_name=model_name,
        model_factory=factory,
        seed=seed,
        lr=lr,
        run_diagnostics=True,
        save_checkpoint=True,
        output_dir=output_dir,
        checkpoint_dir=checkpoint_dir,
    )


def _worker_tune_single_lr(args_tuple: Tuple) -> Dict[str, object]:
    benchmark_name, model_name, cand_lr, n_threads = args_tuple
    torch.set_num_threads(n_threads)
    factory = get_model_factory(model_name)
    res = tune_lr_on_validation(
        benchmark_name=benchmark_name,
        model_name=model_name,
        model_factory=factory,
        lr_grid=(float(cand_lr),),
        output_dir=None,
    )
    return {
        "benchmark": benchmark_name,
        "model": model_name,
        "trial": res["trials"][0],
    }


def _aggregate_and_save_tuning(
    benchmark_name: str,
    model_name: str,
    trials: List[Dict[str, object]],
    output_dir: str,
) -> Dict[str, object]:
    spec = BENCHMARKS[benchmark_name]
    trials_sorted = sorted(trials, key=lambda t: float(t["lr"]))
    best_lr = float(trials_sorted[0]["lr"])
    best_val: Optional[float] = None
    for tr in trials_sorted:
        v = tr["best_val_primary"]
        if v is not None and int(tr["nan_inf_events"]) == 0:
            if best_val is None or ((v > best_val) if spec.higher_is_better else (v < best_val)):
                best_val = float(v)
                best_lr = float(tr["lr"])

    summary = {
        "benchmark": benchmark_name,
        "model": model_name,
        "tune_seed": LR_TUNE_SEED,
        "tune_epochs": spec.val_tune_epochs,
        "selected_lr": best_lr,
        "best_val_primary": best_val,
        "trials": trials_sorted,
    }
    out_path = os.path.join(output_dir, benchmark_name, model_name)
    os.makedirs(out_path, exist_ok=True)
    with open(os.path.join(out_path, "lr_tuning.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def resolve_lr(
    benchmark_name: str,
    model_name: str,
    output_dir: str,
    lr_override: Optional[float],
) -> float:
    if lr_override is not None:
        return float(lr_override)
    tune_path = os.path.join(output_dir, benchmark_name, model_name, "lr_tuning.json")
    if os.path.isfile(tune_path):
        with open(tune_path) as f:
            return float(json.load(f)["selected_lr"])
    spec, _, _ = load_benchmark_datasets(benchmark_name)
    return float(spec.default_lr)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--benchmarks", nargs="+", default=BENCHMARK_ORDER)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(FIXED_SEEDS))
    parser.add_argument("--tune", action="store_true", help="Run validation-only LR tuning first")
    parser.add_argument("--tune-only", action="store_true", help="Exit after validation-only LR tuning")
    parser.add_argument("--max-jobs", type=int, default=0, help="If >0, dispatch at most N pending jobs")
    parser.add_argument("--lr", type=float, default=None, help="Explicit LR override")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes")
    parser.add_argument("--threads-per-worker", type=int, default=1)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--checkpoint-dir", type=str, default="data/checkpoints")
    args = parser.parse_args()

    # Step 1: Validation-only LR tuning parallelized per (benchmark, model, lr)
    selected_lrs: Dict[Tuple[str, str], float] = {}
    if (args.tune or args.tune_only) and args.lr is None:
        trial_jobs = []
        pending_pairs = []
        for bname in args.benchmarks:
            for mname in args.models:
                tune_path = os.path.join(args.output_dir, bname, mname, "lr_tuning.json")
                if args.skip_existing and os.path.isfile(tune_path):
                    with open(tune_path) as f:
                        selected_lrs[(bname, mname)] = float(json.load(f)["selected_lr"])
                else:
                    pending_pairs.append((bname, mname))
                    for cand_lr in LR_TUNE_GRID:
                        trial_jobs.append((bname, mname, cand_lr, args.threads_per_worker))
        if trial_jobs:
            collected: Dict[Tuple[str, str], List[Dict[str, object]]] = {
                pair: [] for pair in pending_pairs
            }
            print(
                f"Dispatching {len(trial_jobs)} LR tuning trials across workers={args.workers}...",
                flush=True,
            )
            if args.workers > 1 and len(trial_jobs) > 1:
                with ProcessPoolExecutor(max_workers=min(args.workers, len(trial_jobs))) as ex:
                    futs = {ex.submit(_worker_tune_single_lr, j): j for j in trial_jobs}
                    for fut in as_completed(futs):
                        r = fut.result()
                        pair = (r["benchmark"], r["model"])
                        collected[pair].append(r["trial"])
                        print(
                            f"  [TRIAL] {pair[0]:22s} | {pair[1]:16s} | "
                            f"lr={r['trial']['lr']:<6g} | val={r['trial']['best_val_primary']:.5f}",
                            flush=True,
                        )
            else:
                for j in trial_jobs:
                    r = _worker_tune_single_lr(j)
                    pair = (r["benchmark"], r["model"])
                    collected[pair].append(r["trial"])
            for bname, mname in pending_pairs:
                summary = _aggregate_and_save_tuning(
                    bname, mname, collected[(bname, mname)], args.output_dir
                )
                selected_lrs[(bname, mname)] = float(summary["selected_lr"])
                print(
                    f"[TUNE] {bname:22s} | {mname:16s} | selected_lr={summary['selected_lr']} | "
                    f"val={summary['best_val_primary']:.5f}",
                    flush=True,
                )
        if args.tune_only:
            print("Tuning wave complete (--tune-only).")
            return
    else:
        for bname in args.benchmarks:
            for mname in args.models:
                selected_lrs[(bname, mname)] = resolve_lr(
                    bname, mname, args.output_dir, args.lr
                )

    # Step 2: Launch all (benchmark, model, seed) training + evaluation jobs
    jobs = []
    for bname in args.benchmarks:
        for mname in args.models:
            lr = selected_lrs[(bname, mname)]
            for seed in args.seeds:
                out_file = os.path.join(args.output_dir, bname, mname, f"seed_{seed}.json")
                if args.skip_existing and os.path.isfile(out_file):
                    print(f"[SKIP] {bname} | {mname} | seed={seed}", flush=True)
                    continue
                jobs.append(
                    (
                        bname,
                        mname,
                        seed,
                        lr,
                        args.output_dir,
                        args.checkpoint_dir,
                        args.threads_per_worker,
                    )
                )

    if args.max_jobs > 0:
        jobs = jobs[: args.max_jobs]

    print(f"Dispatching {len(jobs)} training runs with workers={args.workers}...", flush=True)
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
            futs = {ex.submit(_worker_run_seed, j): j for j in jobs}
            for fut in as_completed(futs):
                r = fut.result()
                pm = r["primary_metric_name"]
                val = r["test_metrics"][pm]
                print(
                    f"[DONE] {r['benchmark']:22s} | {r['model']:16s} | seed={r['seed']:4d} | "
                    f"test_{pm}={val:.5f} | params={r['param_count']} | "
                    f"epoch={r['mean_epoch_sec']:.2f}s | nan={r['nan_inf_events']}",
                    flush=True,
                )
    else:
        for j in jobs:
            r = _worker_run_seed(j)
            pm = r["primary_metric_name"]
            val = r["test_metrics"][pm]
            print(
                f"[DONE] {r['benchmark']:22s} | {r['model']:16s} | seed={r['seed']:4d} | "
                f"test_{pm}={val:.5f} | params={r['param_count']} | "
                f"epoch={r['mean_epoch_sec']:.2f}s | nan={r['nan_inf_events']}",
                flush=True,
            )

    print("\n=== AGGREGATE SUMMARY ===")
    for bname in args.benchmarks:
        for mname in args.models:
            vals, ep_times, params, nans = [], [], [], []
            pm_name = None
            for seed in args.seeds:
                p = os.path.join(args.output_dir, bname, mname, f"seed_{seed}.json")
                if os.path.isfile(p):
                    with open(p) as f:
                        d = json.load(f)
                    pm_name = d["primary_metric_name"]
                    vals.append(d["test_metrics"][pm_name])
                    ep_times.append(d["mean_epoch_sec"])
                    params.append(d["param_count"])
                    nans.append(d["nan_inf_events"])
            if vals:
                print(
                    f"{bname:22s} | {mname:16s} | n={len(vals)} | "
                    f"{pm_name}={np.mean(vals):.5f} +/- {np.std(vals):.5f} | "
                    f"params={params[0]} | epoch={np.mean(ep_times):.2f}s | nans={sum(nans)}"
                )


if __name__ == "__main__":
    main()
