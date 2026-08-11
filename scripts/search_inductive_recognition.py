from __future__ import annotations

import argparse
import json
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
    CalibratorConfig,
    EncoderConfig,
    search_inductive_recognition,
    search_few_shot_calibrators,
    search_recognition_scope,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Select a single-recording, label-free encoder using only the "
            "three-user development population."
        )
    )
    parser.add_argument(
        "--feature-matrix",
        type=Path,
        default=ROOT
        / "results"
        / "unsupervised_benchmark_v2"
        / "unlabeled_feature_matrix.npz",
    )
    parser.add_argument(
        "--selection-csv",
        type=Path,
        default=ROOT / "data" / "wimans_subset" / "benchmark_selection.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "inductive_recognition_search",
    )
    parser.add_argument("--calibration-runs", type=int, default=5)
    parser.add_argument("--calibrator-runs", type=int, default=10)
    parser.add_argument(
        "--skip-encoder-search",
        action="store_true",
        help="Reuse the existing development search manifest and run naming-layer search only.",
    )
    args = parser.parse_args()
    manifest_path = args.output_dir / "search_manifest.json"
    if not args.skip_encoder_search:
        outputs = search_inductive_recognition(
            args.feature_matrix,
            args.selection_csv,
            args.output_dir,
            calibration_runs=args.calibration_runs,
        )
        print("Development-only inductive recognition search completed.")
        for name, path in outputs.items():
            print(f"{name}: {path}")
        manifest_path = outputs["manifest"]
    elif not manifest_path.exists():
        raise FileNotFoundError(
            "--skip-encoder-search requires an existing search_manifest.json"
        )
    search_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    encoder_config = EncoderConfig(**search_manifest["chosen_config"])
    calibrator_outputs = search_few_shot_calibrators(
        args.feature_matrix,
        args.selection_csv,
        args.output_dir,
        encoder_config,
        calibration_runs=args.calibrator_runs,
    )
    print("Development-only few-shot calibrator search completed.")
    for name, path in calibrator_outputs.items():
        print(f"calibrator_{name}: {path}")
    calibrator_manifest = json.loads(
        calibrator_outputs["manifest"].read_text(encoding="utf-8")
    )
    calibrator_config = CalibratorConfig(
        **calibrator_manifest["chosen_calibrator"]
    )
    scope_outputs = search_recognition_scope(
        args.feature_matrix,
        args.selection_csv,
        args.output_dir,
        encoder_config,
        calibrator_config,
        calibration_runs=args.calibrator_runs,
    )
    print("Development-only deployment-scope search completed.")
    for name, path in scope_outputs.items():
        print(f"scope_{name}: {path}")


if __name__ == "__main__":
    main()
