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

from wimans_pipeline.movement_enhancement import run_movement_enhancement  # noqa: E402


def recording_arg(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Expected LABEL=TIMELINE.csv")
    label, timeline = value.split("=", 1)
    if not label or not timeline:
        raise argparse.ArgumentTypeError("Expected LABEL=TIMELINE.csv")
    return label, Path(timeline)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the fixed software-only movement enhancement study.")
    parser.add_argument("--development", type=recording_arg, required=True)
    parser.add_argument("--replication", type=recording_arg, required=True)
    parser.add_argument("--stress-test", type=recording_arg, required=True)
    parser.add_argument("--roi-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--permutations", type=int, default=199)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    recordings = (
        (*args.development, "development"),
        (*args.replication, "replication"),
        (*args.stress_test, "stress_test"),
    )
    paths = run_movement_enhancement(
        recordings, args.output_dir, ROOT, args.roi_config, args.runs, args.permutations
    )
    print("Movement enhancement study completed.")
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
