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

from wimans_pipeline.unsupervised_refinement import (  # noqa: E402
    FROZEN_CONSENSUS_MEMBERS,
    PERFORMANCE_CONSENSUS_MEMBERS,
    run_consensus_refinement,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the frozen post-hoc WiMANS consensus refinement."
    )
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
        "--original-results",
        type=Path,
        default=ROOT
        / "results"
        / "unsupervised_generalization_holdout"
        / "holdout_stratum_results.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
    )
    parser.add_argument(
        "--configuration", choices=("balanced", "performance"), default="balanced"
    )
    parser.add_argument("--permutations", type=int, default=1999)
    parser.add_argument("--stability-runs", type=int, default=10)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    members = (
        FROZEN_CONSENSUS_MEMBERS
        if arguments.configuration == "balanced"
        else PERFORMANCE_CONSENSUS_MEMBERS
    )
    output_dir = arguments.output_dir or (
        ROOT / "results" / f"unsupervised_consensus_refinement_{arguments.configuration}"
    )
    outputs = run_consensus_refinement(
        arguments.feature_matrix,
        arguments.selection_csv,
        arguments.original_results,
        output_dir,
        arguments.permutations,
        arguments.stability_runs,
        members,
        arguments.configuration,
    )
    print("Post-hoc unsupervised consensus refinement completed.")
    for name, path in outputs.items():
        print(f"{name}: {path}")
