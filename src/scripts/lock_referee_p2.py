"""Lock the Phase 2 referee: SHA-256 hash all reference_p2/*, src/benchmark_p2/*,
and every generated Tier 3 dataset split BEFORE designing any Phase 2 cell.
"""

from datetime import datetime, timezone
import hashlib
import json
import os
from typing import Dict, List

from src.benchmark_p2.config import (
    P2_BENCHMARK_ORDER,
    P2_FIXED_SEEDS,
    P2_MAX_PARAM_RATIO,
    P2_MAX_RUNTIME_RATIO,
)
from src.benchmark_p2.dataset import StiffRolloutDataset
from src.benchmark_p2.runner import load_p2_benchmark

P2_LOCK_PATH = "results_p2/referee_lock_p2.json"

P2_LOCKED_BENCHMARK_FILES: List[str] = [
    "src/benchmark_p2/__init__.py",
    "src/benchmark_p2/config.py",
    "src/benchmark_p2/metrics.py",
    "src/benchmark_p2/dataset.py",
    "src/benchmark_p2/tier3_vdp.py",
    "src/benchmark_p2/tier3_rober.py",
    "src/benchmark_p2/tier3_pollu.py",
    "src/benchmark_p2/tier3_hh.py",
    "src/benchmark_p2/diagnostics.py",
    "src/benchmark_p2/runner.py",
]


def list_reference_p2_files(root: str = "reference_p2") -> List[str]:
    files: List[str] = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            rel = os.path.join(dirpath, fn).replace("\\", "/")
            files.append(rel)
    return sorted(files)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint_p2_dataset(ds: StiffRolloutDataset) -> Dict[str, object]:
    h = hashlib.sha256()
    h.update(ds.x.numpy().tobytes())
    h.update(ds.dt.numpy().tobytes())
    h.update(ds.y.numpy().tobytes())
    h.update(ds.y_raw.tobytes())
    h.update(ds.t.tobytes())
    h.update(ds.mean.tobytes())
    h.update(ds.std.tobytes())
    return {
        "num_samples": len(ds),
        "seq_len": int(ds.x.shape[1]),
        "in_features": int(ds.x.shape[2]),
        "state_dim": int(ds.y.shape[2]),
        "dt_min": float(ds.dt[:, 1:].min().item()),
        "dt_max": float(ds.dt[:, 1:].max().item()),
        "sha256": h.hexdigest(),
    }


def build_p2_lock_manifest() -> Dict[str, object]:
    ref_files = list_reference_p2_files("reference_p2")
    code_files = ref_files + P2_LOCKED_BENCHMARK_FILES
    code_hashes = {path: sha256_file(path) for path in code_files}

    dataset_hashes: Dict[str, Dict[str, Dict[str, object]]] = {}
    for bname in P2_BENCHMARK_ORDER:
        _, splits = load_p2_benchmark(bname)
        dataset_hashes[bname] = {
            sname: fingerprint_p2_dataset(ds) for sname, ds in sorted(splits.items())
        }

    return {
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "fixed_seeds": list(P2_FIXED_SEEDS),
        "max_param_ratio": P2_MAX_PARAM_RATIO,
        "max_runtime_ratio": P2_MAX_RUNTIME_RATIO,
        "reference_p2_file_count": len(ref_files),
        "benchmark_p2_file_count": len(P2_LOCKED_BENCHMARK_FILES),
        "code_sha256": code_hashes,
        "dataset_sha256": dataset_hashes,
    }


def main() -> None:
    os.makedirs(os.path.dirname(P2_LOCK_PATH), exist_ok=True)
    manifest = build_p2_lock_manifest()
    with open(P2_LOCK_PATH, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote Phase 2 referee lock manifest to {P2_LOCK_PATH}")
    print(
        f"Locked {manifest['reference_p2_file_count']} reference_p2 files, "
        f"{manifest['benchmark_p2_file_count']} benchmark_p2 files, and "
        f"{len(manifest['dataset_sha256'])} Tier 3 benchmarks."
    )
    for bname, splits in manifest["dataset_sha256"].items():
        summary = ", ".join(
            f"{k}(N={v['num_samples']},T={v['seq_len']},dt=[{v['dt_min']:.1e},{v['dt_max']:.1e}])"
            for k, v in splits.items()
        )
        print(f"  {bname}: {summary}")


if __name__ == "__main__":
    main()
