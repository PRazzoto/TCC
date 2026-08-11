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

from wimans_pipeline.enhanced_pilot import run_enhanced_pilot  # noqa: E402


def recording_arg(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Expected LABEL=TIMELINE.csv")
    label, timeline = value.split("=", 1)
    if not label or not timeline:
        raise argparse.ArgumentTypeError("Expected LABEL=TIMELINE.csv")
    return label, Path(timeline)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the fixed enhanced multi-recording CSI pilot.")
    parser.add_argument("--development", type=recording_arg, required=True)
    parser.add_argument("--validation", type=recording_arg, required=True)
    parser.add_argument("--stress-test", type=recording_arg, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--iva-runs", type=int, default=20)
    parser.add_argument("--permutations", type=int, default=199)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    recordings = (
        (*args.development, "development"),
        (*args.validation, "validation"),
        (*args.stress_test, "stress_test"),
    )
    paths = run_enhanced_pilot(
        recordings=recordings,
        output_dir=args.output_dir,
        repo_root=ROOT,
        iva_runs=args.iva_runs,
        permutations=args.permutations,
    )
    print("Enhanced multiuser pilot completed.")
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
