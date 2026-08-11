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

from wimans_pipeline.phase_recognition import (  # noqa: E402
    search_phase_recognition,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select amplitude/phase recognition using development only."
    )
    parser.add_argument("--feature-matrix", type=Path, required=True)
    parser.add_argument("--selection-csv", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "phase_recognition_search",
    )
    parser.add_argument("--calibration-runs", type=int, default=5)
    parser.add_argument("--calibrator-runs", type=int, default=10)
    args = parser.parse_args()
    outputs = search_phase_recognition(
        args.feature_matrix,
        args.selection_csv,
        args.output_dir,
        args.calibration_runs,
        args.calibrator_runs,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
