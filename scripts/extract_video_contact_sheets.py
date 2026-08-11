from __future__ import annotations

import argparse
import math
from pathlib import Path

import imageio.v3 as iio
import matplotlib.pyplot as plt
import numpy as np


def extract_contact_sheets(video: Path, output_dir: Path, sample_fps: float = 20.0) -> list[Path]:
    """Extract timestamped contact sheets without modifying the source video."""
    if sample_fps <= 0:
        raise ValueError("sample_fps must be positive")
    metadata = iio.immeta(video, plugin="FFMPEG")
    source_fps = float(metadata["fps"])
    if source_fps <= 0:
        raise ValueError(f"Video reports an invalid frame rate: {source_fps}")
    frames = list(iio.imiter(video, plugin="FFMPEG"))
    if not frames:
        raise ValueError(f"No frames decoded from {video}")
    sample_count = max(2, int(math.floor((len(frames) - 1) / source_fps * sample_fps)) + 1)
    indices = np.unique(np.rint(np.arange(sample_count) * source_fps / sample_fps).astype(int))
    indices = indices[indices < len(frames)]

    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    per_sheet = 20
    for page, start in enumerate(range(0, len(indices), per_sheet), start=1):
        page_indices = indices[start : start + per_sheet]
        fig, axes = plt.subplots(4, 5, figsize=(15, 8.5), squeeze=False)
        for axis in axes.flat:
            axis.axis("off")
        for axis, frame_index in zip(axes.flat, page_indices):
            axis.imshow(frames[int(frame_index)])
            axis.set_title(f"t={frame_index / source_fps:.3f}s  frame={frame_index}", fontsize=8)
            axis.axis("off")
        fig.suptitle(f"{video.stem} — contact sheet {page} — sampled at {sample_fps:g} FPS")
        fig.tight_layout()
        path = output_dir / f"{video.stem}_contact_{page:02d}.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        paths.append(path)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract timestamped MP4 contact sheets for annotation.")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=20.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for path in extract_contact_sheets(args.video, args.output_dir, args.fps):
        print(path)


if __name__ == "__main__":
    main()
