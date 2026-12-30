"""Run locked Phase 1 benchmarks for unified Phase 2 models without modifying Phase 1 artifacts.

Writes all LR-tuning and 5-seed outputs strictly under results_p2/phase1_regression/
and checkpoints under data/checkpoints_p2/phase1_regression/, invoking Phase 1's
locked src.benchmark.runner unchanged.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from typing import Dict, Tuple
import torch

from src.benchmark.config import BENCHMARK_ORDER, BENCHMARKS, FIXED_SEEDS
from src.benchmark.runner import (
    load_benchmark_datasets,
    train_and_evaluate_single_seed,
    tune_lr_on_validation,
)
from src.models.p2_registry import get_p2_model_factory


def _tune_job(args: Tuple[str, str, str, int]) -> Tuple[str, str, float]:
    bname, mname, out_dir, threads = args
    torch.set_num_threads(threads)
    tune_path = os.path.join(out_dir, bname, mname, "lr_tuning.json")
    if os.path.isfile(tune_path):
        with open(tune_path) as f:
            return bname, mname, float(json.load(f)["selected_lr"])
    factory = get_p2_model_factory(mname)
    rec = tune_lr_on_validation(bname, mname, factory, output_dir=out_dir)
    return bname, mname, float(rec["selected_lr"])


def _seed_job(
    args: Tuple[str, str, int, float, str, str, int, bool]
) -> Tuple[str, str, int, str, float, int, float]:
    bname, mname, seed, lr, out_dir, ckpt_dir, threads, skip_existing = args
    torch.set_num_threads(threads)
    res_path = os.path.join(out_dir, bname, mname, f"seed_{seed}.json")
    spec_pm = BENCHMARKS[bname].primary_metric
    if skip_existing and os.path.isfile(res_path):
        with open(res_path) as f:
            d = json.load(f)
        return (
            bname,
            mname,
            seed,
            spec_pm,
            float(d["test_metrics"][spec_pm]),
            int(d["nan_inf_events"]),
            float(d["total_train_sec"]),
        )
    factory = get_p2_model_factory(mname)
    res = train_and_evaluate_single_seed(
        benchmark_name=bname,
        model_name=mname,
        model_factory=factory,
        seed=seed,
        lr=lr,
        run_diagnostics=True,
        save_checkpoint=True,
        output_dir=out_dir,
        checkpoint_dir=ckpt_dir,
    )
    pm = res["primary_metric_name"]
    return (
        bname,
        mname,
        seed,
        pm,
        float(res["test_metrics"][pm]),
        int(res["nan_inf_events"]),
        float(res["total_train_sec"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmarks", nargs="+", default=BENCHMARK_ORDER)
    parser.add_argument("--models", nargs="+", default=["ms_ercfc"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(FIXED_SEEDS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads-per-worker", type=int, default=1)
    parser.add_argument("--output-dir", type=str, default="results_p2/phase1_regression")
    parser.add_argument("--checkpoint-dir", type=str, default="data/checkpoints_p2/phase1_regression")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--lr", type=float, default=None)
    args = parser.parse_args()

    # Pre-warm locked Phase 1 dataset loaders once
    for bname in args.benchmarks:
        load_benchmark_datasets(bname)

    selected_lrs: Dict[Tuple[str, str], float] = {}
    if args.lr is None:
        tune_jobs = [
            (bname, mname, args.output_dir, args.threads_per_worker)
            for bname in args.benchmarks
            for mname in args.models
        ]
        print(f"=== Tuning Phase 1 LR for {len(tune_jobs)} pairs ===", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for fut in as_completed([ex.submit(_tune_job, j) for j in tune_jobs]):
                bname, mname, lr = fut.result()
                selected_lrs[(bname, mname)] = lr
                print(f"[P1-TUNE] {bname:22s} | {mname:14s} | lr={lr:.1e}", flush=True)
    else:
        for bname in args.benchmarks:
            for mname in args.models:
                selected_lrs[(bname, mname)] = args.lr

    seed_jobs = [
        (
            bname,
            mname,
            seed,
            selected_lrs[(bname, mname)],
            args.output_dir,
            args.checkpoint_dir,
            args.threads_per_worker,
            args.skip_existing,
        )
        for bname in args.benchmarks
        for mname in args.models
        for seed in args.seeds
    ]
    print(f"=== Running {len(seed_jobs)} Phase 1 regression seeds ===", flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(_seed_job, j) for j in seed_jobs]):
            bname, mname, seed, pm, val, nans, sec = fut.result()
            done += 1
            print(
                f"[{done:2d}/{len(seed_jobs)}] {bname:22s} | {mname:14s} | seed={seed:4d} "
                f"| {pm}={val:.5f} | nans={nans} | train={sec:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
