from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wimans_pipeline.unsupervised_holdout import run_generalization_holdout  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the frozen unlabeled WiMANS holdout.")
    parser.add_argument(
        "--subset-dir", type=Path,
        default=ROOT / "data" / "wimans_generalization_holdout",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "results" / "unsupervised_generalization_holdout",
    )
    parser.add_argument("--permutations", type=int, default=1999)
    parser.add_argument("--stability-runs", type=int, default=10)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    paths = run_generalization_holdout(
        arguments.subset_dir, arguments.output_dir,
        permutations=arguments.permutations, stability_runs=arguments.stability_runs,
    )
    print("Confirmatory unsupervised holdout completed.")
    for name, path in paths.items():
        print(f"{name}: {path}")
