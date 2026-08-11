from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wimans_pipeline.evaluation_integrity import run_evaluation_integrity  # noqa: E402


def recording_arg(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Expected LABEL=TIMELINE.csv")
    label, timeline = value.split("=", 1)
    if not label or not timeline:
        raise argparse.ArgumentTypeError("Expected LABEL=TIMELINE.csv")
    return label, Path(timeline)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rebuild video references and re-score frozen movement components."
    )
    parser.add_argument("--development", type=recording_arg, required=True)
    parser.add_argument("--replication", type=recording_arg, required=True)
    parser.add_argument("--stress-test", type=recording_arg, required=True)
    parser.add_argument("--roi-keyframes", type=Path, required=True)
    parser.add_argument("--frozen-results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-runs", type=int, default=1999)
    parser.add_argument("--permutations", type=int, default=999)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    recordings = (
        (*args.development, "development"),
        (*args.replication, "replication"),
        (*args.stress_test, "stress_test"),
    )
    paths = run_evaluation_integrity(
        recordings=recordings,
        roi_keyframes=args.roi_keyframes,
        frozen_results_dir=args.frozen_results_dir,
        output_dir=args.output_dir,
        bootstrap_runs=args.bootstrap_runs,
        permutations=args.permutations,
        repo_root=ROOT,
    )
    print("Evaluation-integrity study completed without separator invocation.")
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
