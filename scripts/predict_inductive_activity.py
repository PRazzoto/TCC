from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wimans_pipeline.inductive_recognition import (  # noqa: E402
    FittedActivityRecognizer,
    UnlabeledDomainModel,
    predict_inductive_recording,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Recognize one WiMANS-format CSI amplitude recording with frozen "
            "domain and few-shot models."
        )
    )
    parser.add_argument("amplitude_npy", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--recognizer", type=Path, required=True)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    amplitudes = np.load(args.amplitude_npy, allow_pickle=False)
    model = UnlabeledDomainModel.load(args.model)
    recognizer = FittedActivityRecognizer.load(args.recognizer)
    result = predict_inductive_recording(amplitudes, model, recognizer)
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
