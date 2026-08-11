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

from wimans_pipeline.multiuser_pilot import DEFAULT_METHODS, run_multiuser_pilot  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the label-blind multiuser activity-separation pilot.")
    parser.add_argument("--label", required=True)
    parser.add_argument("--timeline", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=DEFAULT_METHODS, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=20, help="FastICA seeds (default: 20).")
    parser.add_argument("--permutations", type=int, default=199, help="Circular timeline permutations.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = run_multiuser_pilot(
        label=args.label,
        timeline_path=args.timeline,
        methods=args.methods,
        output_dir=args.output_dir,
        repo_root=ROOT,
        seeds=args.seeds,
        permutations=args.permutations,
    )
    print("Multiuser pilot completed.")
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
