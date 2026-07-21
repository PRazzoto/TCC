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

from wimans_pipeline.fair_comparison import run_fair_comparison  # noqa: E402


def main() -> None:
    args = parse_args()
    paths = run_fair_comparison(
        label=args.label,
        seeds=args.seeds,
        output_dir=args.output_dir,
        repo_root=ROOT,
    )
    print("Fair comparison completed.")
    for name, path in paths.items():
        print(f"{name}: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fair WiMANS method/window comparison.")
    parser.add_argument("--label", required=True)
    parser.add_argument("--seeds", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    main()
