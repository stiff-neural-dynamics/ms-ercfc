"""CLI runner for parallel multi-seed Phase 2 (Tier 3) stiff benchmark sweeps."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from typing import Dict, List, Optional, Tuple
import torch

from src.benchmark_p2.config import P2_BENCHMARK_ORDER, P2_FIXED_SEEDS
from src.benchmark_p2.runner import (
    load_p2_benchmark,
    train_and_evaluate_p2_seed,
    tune_p2_learning_rate,
)
from src.models.p2_registry import get_p2_model_factory


def _run_tune_job(args: Tuple[str, str, str, int]) -> Tuple[str, str, float]:
    bname, mname, out_dir, threads = args
    torch.set_num_threads(threads)
    tune_path = os.path.join(out_dir, bname, mname, "lr_tune.json")
    if os.path.isfile(tune_path):
        with open(tune_path) as f:
            rec = json.load(f)
        return bname, mname, float(rec["selected_lr"])
    factory = get_p2_model_factory(mname)
    rec = tune_p2_learning_rate(bname, mname, factory, output_dir=out_dir)
    return bname, mname, float(rec["selected_lr"])


def _run_seed_job(
    args: Tuple[str, str, int, float, str, str, int, bool, bool]
) -> Tuple[str, str, int, float, int, float]:
    bname, mname, seed, lr, out_dir, ckpt_dir, threads, skip_existing, run_diag = args
    torch.set_num_threads(threads)
    res_path = os.path.join(out_dir, bname, mname, f"seed_{seed}.json")
    if skip_existing and os.path.isfile(res_path):
        with open(res_path) as f:
            d = json.load(f)
        return (
            bname,
            mname,
            seed,
            float(d["test_metrics"]["nrmse"]),
            int(d["nan_inf_events"]),
            float(d["total_train_sec"]),
        )
    factory = get_p2_model_factory(mname)
    res = train_and_evaluate_p2_seed(
        benchmark_name=bname,
        model_name=mname,
        model_factory=factory,
        seed=seed,
        lr=lr,
        run_diagnostics=run_diag,
        save_checkpoint=True,
        output_dir=out_dir,
        checkpoint_dir=ckpt_dir,
    )
    return (
        bname,
        mname,
        seed,
        float(res["test_metrics"]["nrmse"]),
        int(res["nan_inf_events"]),
        float(res["total_train_sec"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmarks", nargs="+", default=P2_BENCHMARK_ORDER)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(P2_FIXED_SEEDS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads-per-worker", type=int, default=1)
    parser.add_argument("--output-dir", type=str, default="results_p2")
    parser.add_argument("--checkpoint-dir", type=str, default="data/checkpoints_p2")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--no-tune", action="store_true")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--no-diagnostics", action="store_true")
    args = parser.parse_args()

    # Pre-warm dataset cache once in parent process
    for bname in args.benchmarks:
        load_p2_benchmark(bname)

    selected_lrs: Dict[Tuple[str, str], float] = {}
    if not args.no_tune and args.lr is None:
        tune_jobs = [
            (bname, mname, args.output_dir, args.threads_per_worker)
            for bname in args.benchmarks
            for mname in args.models
        ]
        print(f"=== Tuning LR for {len(tune_jobs)} (benchmark, model) pairs ===", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_run_tune_job, j) for j in tune_jobs]
            for fut in as_completed(futs):
                bname, mname, lr = fut.result()
                selected_lrs[(bname, mname)] = lr
                print(f"[TUNE] {bname:16s} | {mname:18s} | selected_lr={lr:.1e}", flush=True)
    else:
        for bname in args.benchmarks:
            for mname in args.models:
                tune_path = os.path.join(args.output_dir, bname, mname, "lr_tune.json")
                if args.lr is not None:
                    selected_lrs[(bname, mname)] = args.lr
                elif os.path.isfile(tune_path):
                    with open(tune_path) as f:
                        selected_lrs[(bname, mname)] = float(json.load(f)["selected_lr"])
                else:
                    selected_lrs[(bname, mname)] = 3e-3

    seed_jobs = []
    for bname in args.benchmarks:
        for mname in args.models:
            lr = selected_lrs[(bname, mname)]
            for seed in args.seeds:
                seed_jobs.append(
                    (
                        bname,
                        mname,
                        seed,
                        lr,
                        args.output_dir,
                        args.checkpoint_dir,
                        args.threads_per_worker,
                        args.skip_existing,
                        not args.no_diagnostics,
                    )
                )

    print(f"=== Running {len(seed_jobs)} Tier 3 seed jobs with {args.workers} workers ===", flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_seed_job, j) for j in seed_jobs]
        for fut in as_completed(futs):
            bname, mname, seed, nrmse, nans, sec = fut.result()
            done += 1
            print(
                f"[{done:3d}/{len(seed_jobs)}] {bname:16s} | {mname:18s} | seed={seed:4d} "
                f"| test_nrmse={nrmse:.4f} | nans={nans} | train={sec:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
