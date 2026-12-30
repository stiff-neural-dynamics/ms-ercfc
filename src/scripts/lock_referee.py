"""Lock the referee: compute and store SHA-256 hashes of all benchmark code,
reference files, and generated/loaded dataset splits.

Run once BEFORE designing or iterating on any new model architecture.
"""

import hashlib
import json
import os
from datetime import datetime, timezone
from typing import Dict, List

import numpy as np

from src.benchmark.config import BENCHMARK_ORDER, FIXED_SEEDS, MAX_PARAM_RATIO, MAX_RUNTIME_RATIO
from src.benchmark.runner import load_benchmark_datasets

LOCKED_CODE_FILES: List[str] = [
    "reference/torch_cfc_DFA.py",
    "reference/Hasani_2022_CfC.pdf",
    ".gitignore",
    "src/models/base.py",
    "src/benchmark/__init__.py",
    "src/benchmark/config.py",
    "src/benchmark/metrics.py",
    "src/benchmark/tier1_xor.py",
    "src/benchmark/tier1_oscillator.py",
    "src/benchmark/tier2_walker2d.py",
    "src/benchmark/tier2_physionet.py",
    "src/benchmark/diagnostics.py",
    "src/benchmark/runner.py",
]

LOCK_PATH = "results/referee_lock.json"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint_dataset(ds) -> Dict[str, object]:
    h = hashlib.sha256()
    n = len(ds)
    if hasattr(ds, "events"):
        h.update(ds.events.numpy().tobytes())
        h.update(ds.dts.numpy().tobytes())
        h.update(ds.mask.numpy().tobytes())
        h.update(ds.labels.numpy().tobytes())
    elif hasattr(ds, "x") and hasattr(ds, "dt") and hasattr(ds, "y"):
        h.update(ds.x.numpy().tobytes())
        h.update(ds.dt.numpy().tobytes())
        h.update(ds.y.numpy().tobytes())
    elif hasattr(ds, "records"):
        h.update(ds.data_min.tobytes())
        h.update(ds.data_span.tobytes())
        for rid, tt, vals, mask, label in ds.records:
            h.update(rid.encode("utf-8"))
            h.update(np.asarray(tt, dtype=np.float32).tobytes())
            h.update(np.asarray(vals, dtype=np.float32).tobytes())
            h.update(np.asarray(mask, dtype=np.float32).tobytes())
            h.update(np.int64(label).tobytes())
    else:
        raise TypeError(f"Unsupported dataset type for fingerprinting: {type(ds)}")
    return {"num_samples": n, "sha256": h.hexdigest()}


def build_lock_manifest() -> Dict[str, object]:
    file_hashes = {path: sha256_file(path) for path in LOCKED_CODE_FILES}
    dataset_hashes: Dict[str, Dict[str, Dict[str, object]]] = {}
    for bname in BENCHMARK_ORDER:
        _, datasets, _ = load_benchmark_datasets(bname)
        dataset_hashes[bname] = {
            split: fingerprint_dataset(ds) for split, ds in datasets.items()
        }
    return {
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "fixed_seeds": list(FIXED_SEEDS),
        "max_param_ratio": MAX_PARAM_RATIO,
        "max_runtime_ratio": MAX_RUNTIME_RATIO,
        "code_sha256": file_hashes,
        "dataset_sha256": dataset_hashes,
    }


def main() -> None:
    os.makedirs(os.path.dirname(LOCK_PATH), exist_ok=True)
    manifest = build_lock_manifest()
    with open(LOCK_PATH, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote referee lock manifest to {LOCK_PATH}")
    print(f"Locked {len(manifest['code_sha256'])} code/reference files and {len(manifest['dataset_sha256'])} benchmarks.")


if __name__ == "__main__":
    main()
