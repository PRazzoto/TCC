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
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wimans_pipeline.unsupervised_confidence import run_confidence_audit  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit label-free confidence for frozen clusters.")
    parser.add_argument(
        "--feature-matrix",
        type=Path,
        default=ROOT
        / "results"
        / "unsupervised_generalization_holdout"
        / "holdout_feature_matrix.npz",
    )
    parser.add_argument(
        "--selection-csv",
        type=Path,
        default=ROOT / "data" / "wimans_generalization_holdout" / "benchmark_selection.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "unsupervised_confidence_audit",
    )
    parser.add_argument("--stability-runs", type=int, default=10)
    parser.add_argument("--permutations", type=int, default=1999)
    args = parser.parse_args()
    outputs = run_confidence_audit(
        args.feature_matrix,
        args.selection_csv,
        args.output_dir,
        args.stability_runs,
        args.permutations,
    )
    print("Unsupervised confidence audit completed.")
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
