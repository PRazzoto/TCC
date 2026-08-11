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

from wimans_pipeline.inductive_recognition import (  # noqa: E402
    run_inductive_recognition,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Fit the development-only inductive recognizer and run a post-hoc "
            "evaluation without target-batch refitting."
        )
    )
    parser.add_argument(
        "--development-features",
        type=Path,
        default=ROOT
        / "results"
        / "unsupervised_benchmark_v2"
        / "unlabeled_feature_matrix.npz",
    )
    parser.add_argument(
        "--development-selection",
        type=Path,
        default=ROOT / "data" / "wimans_subset" / "benchmark_selection.csv",
    )
    parser.add_argument(
        "--evaluation-features",
        type=Path,
        default=ROOT
        / "results"
        / "unsupervised_generalization_holdout"
        / "holdout_feature_matrix.npz",
    )
    parser.add_argument(
        "--evaluation-selection",
        type=Path,
        default=ROOT
        / "data"
        / "wimans_generalization_holdout"
        / "benchmark_selection.csv",
    )
    parser.add_argument(
        "--encoder-search-manifest",
        type=Path,
        default=ROOT
        / "results"
        / "inductive_recognition_search"
        / "search_manifest.json",
    )
    parser.add_argument(
        "--calibrator-search-manifest",
        type=Path,
        default=ROOT
        / "results"
        / "inductive_recognition_search"
        / "calibrator_manifest.json",
    )
    parser.add_argument(
        "--scope-search-manifest",
        type=Path,
        default=ROOT
        / "results"
        / "inductive_recognition_search"
        / "scope_manifest.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "inductive_recognition",
    )
    parser.add_argument("--calibration-runs", type=int, default=20)
    parser.add_argument("--permutations", type=int, default=1999)
    parser.add_argument(
        "--skip-packet-loss-validation",
        action="store_true",
        help=(
            "Skip amplitude-array packet-loss simulation for a precomputed "
            "multimodal feature archive."
        ),
    )
    args = parser.parse_args()
    outputs = run_inductive_recognition(
        args.development_features,
        args.development_selection,
        args.evaluation_features,
        args.evaluation_selection,
        args.encoder_search_manifest,
        args.calibrator_search_manifest,
        args.output_dir,
        args.calibration_runs,
        args.permutations,
        recognition_scope_manifest=args.scope_search_manifest,
        run_packet_loss_validation=not args.skip_packet_loss_validation,
    )
    print("Inductive recognition evaluation completed.")
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
