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
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wimans_pipeline.phase_recognition import (  # noqa: E402
    build_phase_fusion_feature_matrix,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build aligned amplitude/phase WiMANS feature matrices."
    )
    parser.add_argument("--subset-dir", type=Path, required=True)
    parser.add_argument("--amplitude-features", type=Path, required=True)
    parser.add_argument("--selection-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build_phase_fusion_feature_matrix(
        args.subset_dir,
        args.amplitude_features,
        args.selection_csv,
        args.output,
    )
    print(json.dumps({key: str(value) for key, value in result.items()}, indent=2))


if __name__ == "__main__":
    main()
