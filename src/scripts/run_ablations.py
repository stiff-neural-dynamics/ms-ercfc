"""Reproducible 5-seed component ablation runner for MS-EICfC.

Evaluates all five architectural component ablations:
- ms_eicfc_no_foh      (FOH phi_1 -> ZOH w_0)
- ms_eicfc_no_rot      (remove SO(2) continuous rotation & phase impulse)
- ms_eicfc_no_haar     (remove Haar log-uniform spectral initialization)
- ms_eicfc_no_laplace  (remove bounded Laplace-FiLM spectral time conditioning)
- ms_eicfc_no_impulse  (remove Strang-split pre/post & phase event impulses)

Runs across the three multi-scale benchmarks (`xor_multiscale`, `oscillator_multiscale`,
`walker2d_bursty`) across all 5 fixed seeds using `ms_eicfc`'s locked validation-selected
learning rates, and writes `results/ablation_summary.json`.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Tuple

import numpy as np
import torch

from src.benchmark.config import BENCHMARKS, FIXED_SEEDS
from src.benchmark.runner import train_and_evaluate_single_seed
from src.models import get_model_factory

ABLATION_MODELS: List[str] = [
    "ms_eicfc_no_foh",
    "ms_eicfc_no_rot",
    "ms_eicfc_no_haar",
    "ms_eicfc_no_laplace",
    "ms_eicfc_no_impulse",
]
ABLATION_BENCHMARKS: List[str] = [
    "xor_multiscale",
    "oscillator_multiscale",
    "walker2d_bursty",
]


def _worker_run(args_tuple: Tuple) -> Dict[str, object]:
    bname, mname, seed, lr, output_dir, checkpoint_dir, n_threads = args_tuple
    torch.set_num_threads(n_threads)
    factory = get_model_factory(mname)
    return train_and_evaluate_single_seed(
        benchmark_name=bname,
        model_name=mname,
        model_factory=factory,
        seed=seed,
        lr=lr,
        run_diagnostics=True,
        save_checkpoint=False,
        output_dir=output_dir,
        checkpoint_dir=checkpoint_dir,
    )


def _load_full_lr(bname: str, output_dir: str) -> float:
    tune_path = os.path.join(output_dir, bname, "ms_eicfc", "lr_tuning.json")
    if os.path.isfile(tune_path):
        with open(tune_path) as f:
            return float(json.load(f)["selected_lr"])
    return float(BENCHMARKS[bname].default_lr)


def summarize_ablations(output_dir: str, seeds: List[int]) -> Dict[str, object]:
    all_models = ["ms_eicfc"] + ABLATION_MODELS
    summary: Dict[str, Dict[str, object]] = {}
    for bname in ABLATION_BENCHMARKS:
        spec = BENCHMARKS[bname]
        summary[bname] = {}
        for mname in all_models:
            vals, finer, coarser, nans = [], [], [], []
            for s in seeds:
                p = os.path.join(output_dir, bname, mname, f"seed_{s}.json")
                if not os.path.isfile(p):
                    continue
                with open(p) as f:
                    d = json.load(f)
                pm = spec.primary_metric
                vals.append(float(d["test_metrics"][pm]))
                finer.append(float(d["zero_shot_dt_shift"]["5x_finer"][pm]))
                coarser.append(float(d["zero_shot_dt_shift"]["5x_coarser"][pm]))
                nans.append(int(d.get("nan_inf_events", 0)))
            summary[bname][mname] = {
                "n_seeds": len(vals),
                "primary_metric": spec.primary_metric,
                "mean": float(np.mean(vals)) if vals else None,
                "std": float(np.std(vals)) if vals else None,
                "shift_5x_finer_mean": float(np.mean(finer)) if finer else None,
                "shift_5x_coarser_mean": float(np.mean(coarser)) if coarser else None,
                "total_nan_inf": int(sum(nans)),
            }
    out_path = os.path.join(output_dir, "ablation_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=ABLATION_MODELS)
    parser.add_argument("--benchmarks", nargs="+", default=ABLATION_BENCHMARKS)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(FIXED_SEEDS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads-per-worker", type=int, default=1)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--checkpoint-dir", type=str, default="data/checkpoints")
    args = parser.parse_args()

    jobs = []
    for bname in args.benchmarks:
        lr = _load_full_lr(bname, args.output_dir)
        for mname in args.models:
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

    print(f"Dispatching {len(jobs)} ablation runs with workers={args.workers}...", flush=True)
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
            futs = {ex.submit(_worker_run, j): j for j in jobs}
            for fut in as_completed(futs):
                r = fut.result()
                pm = r["primary_metric_name"]
                val = r["test_metrics"][pm]
                print(
                    f"[ABL] {r['benchmark']:22s} | {r['model']:20s} | seed={r['seed']:4d} | "
                    f"test_{pm}={val:.5f} | epoch={r['mean_epoch_sec']:.2f}s | nan={r['nan_inf_events']}",
                    flush=True,
                )
    else:
        for j in jobs:
            r = _worker_run(j)
            pm = r["primary_metric_name"]
            val = r["test_metrics"][pm]
            print(
                f"[ABL] {r['benchmark']:22s} | {r['model']:20s} | seed={r['seed']:4d} | "
                f"test_{pm}={val:.5f} | epoch={r['mean_epoch_sec']:.2f}s | nan={r['nan_inf_events']}",
                flush=True,
            )

    summary = summarize_ablations(args.output_dir, args.seeds)
    print("\n=== ABLATION SUMMARY ===")
    for bname, models_dict in summary.items():
        print(f"Benchmark: {bname}")
        for mname, st in models_dict.items():
            if st["mean"] is not None:
                print(
                    f"  {mname:22s}: {st['primary_metric']}={st['mean']:.5f} +/- {st['std']:.5f} "
                    f"(n={st['n_seeds']}, 5x_f={st['shift_5x_finer_mean']:.5f}, "
                    f"5x_c={st['shift_5x_coarser_mean']:.5f}, nan={st['total_nan_inf']})"
                )


if __name__ == "__main__":
    main()
