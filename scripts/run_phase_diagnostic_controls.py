from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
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
    run_inductive_recognition,
)


def _write_manifests(
    directory: Path,
    encoder: EncoderConfig,
    calibrator: CalibratorConfig,
) -> tuple[Path, Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    common = {
        "previous_972_recording_holdout_accessed": False,
        "selection_status": (
            "prespecified_development_candidate_used_for_posthoc_factorial_control"
        ),
    }
    encoder_path = directory / "encoder_manifest.json"
    calibrator_path = directory / "calibrator_manifest.json"
    scope_path = directory / "scope_manifest.json"
    encoder_path.write_text(
        json.dumps(
            {**common, "chosen_config": asdict(encoder)},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    calibrator_path.write_text(
        json.dumps(
            {**common, "chosen_calibrator": asdict(calibrator)},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    scope_path.write_text(
        json.dumps(
            {**common, "chosen_scope": "per_domain"},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return encoder_path, calibrator_path, scope_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run the two missing cells of the amplitude/phase x "
            "prototype/logistic post-hoc diagnostic ablation."
        )
    )
    parser.add_argument(
        "--development-features",
        type=Path,
        default=ROOT
        / "results"
        / "phase_recognition_features"
        / "development_phase_fusion_features_v2.npz",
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
        / "phase_recognition_features"
        / "evaluation_phase_fusion_features_v2.npz",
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
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "phase_recognition_controls",
    )
    parser.add_argument("--calibration-runs", type=int, default=20)
    parser.add_argument("--permutations", type=int, default=1999)
    args = parser.parse_args()

    amplitude = EncoderConfig(
        name="pca_amplitude_only_24",
        view="amplitude_only",
        kind="pca",
        dimensions=24,
    )
    fusion = EncoderConfig(
        name="pca_amplitude_phase_adjacent_24",
        view="amplitude_phase_adjacent",
        kind="pca",
        dimensions=24,
    )
    prototype = CalibratorConfig(
        name="prototype", kind="prototype", regularization=1.0
    )
    logistic = CalibratorConfig(
        name="logistic_1", kind="logistic", regularization=1.0
    )
    controls = (
        ("amplitude_logistic", amplitude, logistic),
        ("fusion_prototype", fusion, prototype),
    )
    for name, encoder, calibrator in controls:
        control_dir = args.output_dir / name
        manifests = _write_manifests(
            args.output_dir / "manifests" / name,
            encoder,
            calibrator,
        )
        outputs = run_inductive_recognition(
            args.development_features,
            args.development_selection,
            args.evaluation_features,
            args.evaluation_selection,
            manifests[0],
            manifests[1],
            control_dir,
            calibration_runs=args.calibration_runs,
            permutations=args.permutations,
            recognition_scope_manifest=manifests[2],
            run_packet_loss_validation=False,
        )
        print(name, outputs["summary"])


if __name__ == "__main__":
    main()
