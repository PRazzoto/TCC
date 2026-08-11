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

from wimans_pipeline.unsupervised_benchmark import run_unsupervised_benchmark  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the label-free WiMANS cross-recording benchmark.")
    parser.add_argument("--subset-dir", type=Path, default=ROOT / "data" / "wimans_subset")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "unsupervised_benchmark")
    parser.add_argument("--permutations", type=int, default=999)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    outputs = run_unsupervised_benchmark(
        arguments.subset_dir, arguments.output_dir, arguments.permutations
    )
    print("Unsupervised benchmark completed.")
    for name, path in outputs.items():
        print(f"{name}: {path}")
