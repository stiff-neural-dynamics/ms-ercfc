"""Export compact seed-42 open-loop rollout trajectories for MS-ER-CfC.

Writes `results_p2/rollouts_seed42_ms_ercfc.json` (~30 KB) containing the exact
denormalized test predictions for the three trajectories plotted in Figure 3:
  - `vdp_stiff` test sample 3
  - `rober_stiff` test sample 0 (canonical IC (1, 0, 0))
  - `hh_stiff_forced` test sample 5

This avoids committing binary `.pt` checkpoints (which are gitignored under `data/`)
while allowing `src/scripts/generate_figures_p2.py` to plot the exact locally trained
seed-42 open-loop rollouts on any machine.
"""

import argparse
import json
import os
import torch

from src.benchmark_p2.runner import load_p2_benchmark
from src.models.p2_registry import get_p2_model_factory


ROLLOUT_SPECS = [
    ("vdp_stiff", 3),
    ("rober_stiff", 0),
    ("hh_stiff_forced", 5),
]


@torch.no_grad()
def export_seed42_rollouts(
    model_name: str = "ms_ercfc",
    ckpt_dir: str = "data/checkpoints_p2",
    output_path: str = "results_p2/rollouts_seed42_ms_ercfc.json",
) -> None:
    payload = {"model": model_name, "seed": 42, "rollouts": {}}
    for bname, sample_idx in ROLLOUT_SPECS:
        spec, splits = load_p2_benchmark(bname)
        ds = splits["test"]
        ckpt = os.path.join(ckpt_dir, bname, model_name, "seed_42.pt")
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(f"Expected seed-42 checkpoint at {ckpt}")
        model = get_p2_model_factory(model_name)(spec)
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            model.load_state_dict(state["state_dict"])
        elif isinstance(state, dict) and "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"])
        else:
            model.load_state_dict(state)
        model.eval()

        x = ds.x[sample_idx : sample_idx + 1]
        dt = ds.dt[sample_idx : sample_idx + 1]
        pred_norm = model(x, dt).cpu().numpy()[0]
        pred_phys = ds.denormalize(pred_norm[None, ...])[0]
        true_phys = ds.y_raw[sample_idx]
        t = ds.t[sample_idx]

        payload["rollouts"][bname] = {
            "sample_idx": sample_idx,
            "t": t.tolist(),
            "y_true": true_phys.tolist(),
            "y_pred": pred_phys.tolist(),
        }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(payload, f)
    size_kb = os.path.getsize(output_path) / 1024.0
    print(f"Exported seed-42 rollouts to {output_path} ({size_kb:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="ms_ercfc")
    parser.add_argument("--ckpt-dir", type=str, default="data/checkpoints_p2")
    parser.add_argument("--output", type=str, default="results_p2/rollouts_seed42_ms_ercfc.json")
    args = parser.parse_args()
    export_seed42_rollouts(args.model, args.ckpt_dir, args.output)


if __name__ == "__main__":
    main()
