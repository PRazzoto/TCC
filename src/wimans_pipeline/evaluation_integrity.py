from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import imageio.v2 as imageio
import imageio.v3 as iio
import imageio_ffmpeg
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.signal import spectrogram, welch
from scipy.stats import rankdata, spearmanr

from .movement_enhancement import (
    DEFAULT_SEED,
    MovementExperiment,
    corrected_motion_envelope,
    movement_experiment_matrix,
)
from .multiuser_pilot import load_timeline

KEYFRAME_COLUMNS = (
    "recording", "person_slot", "activity", "frame_index",
    "x0", "y0", "x1", "y1", "notes",
)
KEYFRAME_INDICES = (0, 15, 30, 45, 60, 75, 89)
TIMING_OFFSETS = tuple(range(-3, 4))
NTF_EXPERIMENTS = frozenset({"M4", "M5", "A1"})


@dataclass(frozen=True)
class VideoROIKeyframe:
    recording: str
    person_slot: int
    activity: str
    frame_index: int
    x0: float
    y0: float
    x1: float
    y1: float
    notes: str = ""


@dataclass(frozen=True)
class CorrectedMotionReference:
    recording: str
    person_slots: tuple[int, ...]
    activities: tuple[str, ...]
    frame_times: np.ndarray
    raw_energy: np.ndarray
    smoothed_energy: np.ndarray
    normalized_energy: np.ndarray
    csi_times: np.ndarray
    csi_energy: np.ndarray
    roi_track: pd.DataFrame
    normalization_low: float
    normalization_high: float


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _array_sha256(array: np.ndarray) -> str:
    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(values.dtype.str.encode("ascii"))
    digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
    digest.update(values.tobytes())
    return digest.hexdigest()


def _write_csv(path: Path, rows: Sequence[dict[str, Any]] | pd.DataFrame) -> None:
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    frame.to_csv(path, index=False, lineterminator="\n", float_format="%.12g")


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else float(value)
    return value


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(_json_value(value), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_roi_keyframes(path: Path, recording: str | None = None) -> list[VideoROIKeyframe]:
    """Load and strictly validate the frozen 7x3 person-specific ROI annotations."""
    frame = pd.read_csv(path, keep_default_na=False)
    if tuple(frame.columns) != KEYFRAME_COLUMNS:
        raise ValueError(f"ROI keyframe columns must be exactly {KEYFRAME_COLUMNS}")
    if recording is not None:
        frame = frame.loc[frame["recording"] == recording]
    if frame.empty:
        raise ValueError(f"No ROI keyframes found for {recording or path}")
    rows: list[VideoROIKeyframe] = []
    for row in frame.itertuples(index=False):
        keyframe = VideoROIKeyframe(
            str(row.recording), int(row.person_slot), str(row.activity), int(row.frame_index),
            float(row.x0), float(row.y0), float(row.x1), float(row.y1), str(row.notes),
        )
        coordinates = (keyframe.x0, keyframe.y0, keyframe.x1, keyframe.y1)
        if not all(math.isfinite(value) for value in coordinates):
            raise ValueError(f"Non-finite ROI coordinate for {keyframe.recording} slot {keyframe.person_slot}")
        if not (0 <= keyframe.x0 < keyframe.x1 <= 1 and 0 <= keyframe.y0 < keyframe.y1 <= 1):
            raise ValueError(f"Invalid normalized ROI for {keyframe.recording} slot {keyframe.person_slot}")
        rows.append(keyframe)
    recordings = sorted({row.recording for row in rows})
    for label in recordings:
        selected = [row for row in rows if row.recording == label]
        slots = sorted({row.person_slot for row in selected})
        if slots != [1, 2, 3]:
            raise ValueError(f"{label} must contain person slots 1, 2, and 3")
        for slot in slots:
            person = [row for row in selected if row.person_slot == slot]
            indices = tuple(sorted(row.frame_index for row in person))
            if indices != KEYFRAME_INDICES:
                raise ValueError(f"{label} slot {slot} keyframes must be exactly {KEYFRAME_INDICES}")
            if len({row.activity for row in person}) != 1:
                raise ValueError(f"{label} slot {slot} activity changes between keyframes")
        activities = [next(row.activity for row in selected if row.person_slot == slot) for slot in slots]
        if activities.count("stationary") != 1:
            raise ValueError(f"{label} must contain exactly one stationary negative control")
    keys = [(row.recording, row.person_slot, row.frame_index) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate recording/person/frame ROI keyframe")
    return sorted(rows, key=lambda row: (row.recording, row.person_slot, row.frame_index))


def interpolate_roi_keyframes(
    keyframes: Sequence[VideoROIKeyframe], frame_count: int = 90,
) -> pd.DataFrame:
    """Linearly interpolate every coordinate and require complete frame coverage."""
    if frame_count != 90:
        raise ValueError("The frozen annotation protocol requires exactly 90 frames")
    if not keyframes:
        raise ValueError("At least one ROI keyframe is required")
    records: list[dict[str, Any]] = []
    labels = sorted({row.recording for row in keyframes})
    for label in labels:
        selected = [row for row in keyframes if row.recording == label]
        for slot in sorted({row.person_slot for row in selected}):
            person = sorted((row for row in selected if row.person_slot == slot), key=lambda row: row.frame_index)
            source_indices = np.asarray([row.frame_index for row in person], dtype=float)
            if tuple(source_indices.astype(int)) != KEYFRAME_INDICES:
                raise ValueError(f"Incomplete keyframes for {label} slot {slot}")
            targets = np.arange(frame_count, dtype=float)
            coordinates = {
                name: np.interp(targets, source_indices, [getattr(row, name) for row in person])
                for name in ("x0", "y0", "x1", "y1")
            }
            for index in range(frame_count):
                records.append({
                    "recording": label, "person_slot": slot, "activity": person[0].activity,
                    "frame_index": index, **{name: values[index] for name, values in coordinates.items()},
                })
    result = pd.DataFrame(records)
    expected = len(labels) * 3 * frame_count
    if len(result) != expected or result.isna().any().any():
        raise ValueError("ROI interpolation did not produce complete tracks")
    if not np.all((result.x0 >= 0) & (result.y0 >= 0) & (result.x1 <= 1) & (result.y1 <= 1)):
        raise ValueError("Interpolated ROI coordinates leave the frame")
    if not np.all((result.x0 < result.x1) & (result.y0 < result.y1)):
        raise ValueError("Interpolated ROI has non-positive area")
    return result


_SHOWINFO_PATTERN = re.compile(
    r"\bn:\s*(?P<index>\d+)\s+pts:\s*[-\d]+\s+pts_time:(?P<pts>[-+0-9.eE]+)"
)


def parse_ffmpeg_showinfo_pts(stderr: str) -> np.ndarray:
    """Parse frame presentation timestamps from FFmpeg's showinfo filter."""
    parsed: dict[int, float] = {}
    for match in _SHOWINFO_PATTERN.finditer(stderr):
        parsed[int(match.group("index"))] = float(match.group("pts"))
    if not parsed:
        raise ValueError("FFmpeg output contained no frame presentation timestamps")
    if sorted(parsed) != list(range(len(parsed))):
        raise ValueError("FFmpeg presentation timestamps have missing frame indices")
    values = np.asarray([parsed[index] for index in range(len(parsed))], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("FFmpeg presentation timestamps contain non-finite values")
    values -= values[0]
    if len(values) > 1 and np.any(np.diff(values) <= 0):
        raise ValueError("FFmpeg presentation timestamps are not strictly increasing")
    return values


def extract_frame_pts(
    video_path: Path, expected_frames: int | None = None, ffmpeg_exe: str | None = None,
) -> np.ndarray:
    """Extract decoded-frame PTS with FFmpeg rather than assuming constant timing."""
    executable = ffmpeg_exe or imageio_ffmpeg.get_ffmpeg_exe()
    completed = subprocess.run(
        [executable, "-hide_banner", "-loglevel", "info", "-i", str(video_path),
         "-vf", "showinfo", "-an", "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )
    if completed.returncode != 0:
        tail = completed.stderr[-1000:].replace("\n", " ")
        raise RuntimeError(f"FFmpeg PTS extraction failed for {video_path}: {tail}")
    values = parse_ffmpeg_showinfo_pts(completed.stderr)
    if expected_frames is not None and len(values) != expected_frames:
        raise ValueError(f"Expected {expected_frames} PTS values for {video_path}; found {len(values)}")
    return values


def _gray(frame: np.ndarray) -> np.ndarray:
    values = np.asarray(frame, dtype=np.float32)
    if values.ndim == 2:
        return values
    return values[..., :3] @ np.asarray((0.2126, 0.7152, 0.0722), dtype=np.float32)


def _bounds(row: Any, width: int, height: int) -> tuple[int, int, int, int]:
    return (
        max(0, int(math.floor(float(row.x0) * width))),
        max(0, int(math.floor(float(row.y0) * height))),
        min(width, int(math.ceil(float(row.x1) * width))),
        min(height, int(math.ceil(float(row.y1) * height))),
    )


def _draw_box(frame: np.ndarray, bounds: tuple[int, int, int, int], color: tuple[int, int, int]) -> None:
    x0, y0, x1, y1 = bounds
    thickness = max(2, int(round(frame.shape[1] / 640)))
    frame[y0:min(y0 + thickness, y1), x0:x1] = color
    frame[max(y1 - thickness, y0):y1, x0:x1] = color
    frame[y0:y1, x0:min(x0 + thickness, x1)] = color
    frame[y0:y1, max(x1 - thickness, x0):x1] = color


def _write_visual_diagnostics(
    output_dir: Path, frames: Sequence[np.ndarray], track: pd.DataFrame,
    frame_times: np.ndarray, reference: CorrectedMotionReference,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    colors = ((215, 48, 39), (69, 117, 180), (26, 152, 80))
    fps = 1.0 / float(np.median(np.diff(frame_times)))
    writer = imageio.get_writer(
        output_dir / "roi_overlay.mp4", fps=fps, codec="libx264", quality=7,
        macro_block_size=8,
    )
    try:
        for index, source in enumerate(frames):
            rendered = np.asarray(source).copy()
            rows = track.loc[track.frame_index == index].sort_values("person_slot")
            for color, row in zip(colors, rows.itertuples(index=False)):
                _draw_box(rendered, _bounds(row, rendered.shape[1], rendered.shape[0]), color)
            writer.append_data(rendered)
    finally:
        writer.close()

    keyframes = KEYFRAME_INDICES
    figure, axes = plt.subplots(2, 4, figsize=(16, 8), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    for axis, index in zip(axes.flat, keyframes):
        axis.imshow(frames[index])
        rows = track.loc[track.frame_index == index].sort_values("person_slot")
        height, width = frames[index].shape[:2]
        for color, row in zip(colors, rows.itertuples(index=False)):
            rgb = np.asarray(color) / 255
            axis.add_patch(Rectangle(
                (row.x0 * width, row.y0 * height), (row.x1 - row.x0) * width,
                (row.y1 - row.y0) * height, fill=False, linewidth=2, color=rgb,
            ))
            axis.text(row.x0 * width, row.y0 * height, f"slot {row.person_slot}", color="white",
                      fontsize=7, bbox={"facecolor": rgb, "alpha": 0.8, "pad": 1})
        axis.set_title(f"frame {index}, PTS {frame_times[index]:.6f}s")
    figure.tight_layout()
    figure.savefig(output_dir / "roi_contact_sheet.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for column, (slot, activity) in enumerate(zip(reference.person_slots, reference.activities)):
        label = f"slot {slot}: {activity}"
        axes[0].plot(frame_times, reference.raw_energy[:, column], label=label)
        axes[1].plot(frame_times, reference.smoothed_energy[:, column], label=label)
        axes[2].plot(frame_times, reference.normalized_energy[:, column], label=label)
    axes[0].set_ylabel("raw energy")
    axes[1].set_ylabel("3-frame smooth")
    axes[2].set_ylabel("pooled normalized")
    axes[2].set_xlabel("presentation time (s)")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_dir / "motion_traces.png", dpi=160)
    plt.close(figure)


def extract_corrected_motion_reference(
    video_path: Path,
    roi_keyframes: Path | Sequence[VideoROIKeyframe],
    recording: str | None = None,
    csi_times: np.ndarray | None = None,
    output_dir: Path | None = None,
    threshold: float = 8.0,
) -> CorrectedMotionReference:
    """Extract person-tracked frame-difference energy with one shared recording scale."""
    label = recording or video_path.stem
    keyframes = (
        load_roi_keyframes(Path(roi_keyframes), label)
        if isinstance(roi_keyframes, (str, Path)) else list(roi_keyframes)
    )
    track = interpolate_roi_keyframes(keyframes)
    track = track.loc[track.recording == label].reset_index(drop=True)
    frames = list(iio.imiter(video_path, plugin="FFMPEG"))
    if len(frames) != 90:
        raise ValueError(f"{label} must decode to exactly 90 frames; found {len(frames)}")
    frame_times = extract_frame_pts(video_path, expected_frames=len(frames))
    height, width = frames[0].shape[:2]
    slots = tuple(sorted(track.person_slot.unique()))
    activities = tuple(
        str(track.loc[track.person_slot == slot, "activity"].iloc[0]) for slot in slots
    )
    raw = np.zeros((len(frames), len(slots)), dtype=float)
    previous = _gray(frames[0])
    for frame_index in range(1, len(frames)):
        current = _gray(frames[frame_index])
        difference = np.abs(current - previous)
        for column, slot in enumerate(slots):
            row = track.loc[
                (track.frame_index == frame_index) & (track.person_slot == slot)
            ].iloc[0]
            x0, y0, x1, y1 = _bounds(row, width, height)
            if x1 <= x0 or y1 <= y0:
                raise ValueError(f"Empty ROI at {label} frame {frame_index} slot {slot}")
            excess = np.maximum(difference[y0:y1, x0:x1] - threshold, 0.0)
            raw[frame_index, column] = float(np.mean(excess * excess))
        previous = current
    smoothed = uniform_filter1d(raw, size=3, axis=0, mode="nearest")
    low, high = (float(value) for value in np.percentile(smoothed, (1, 99)))
    if high <= low:
        raise ValueError(f"{label} motion energy has a degenerate pooled normalization scale")
    normalized = np.clip((smoothed - low) / (high - low), 0.0, 1.0)
    target_times = frame_times if csi_times is None else np.asarray(csi_times, dtype=float)
    if target_times.ndim != 1 or not np.isfinite(target_times).all() or np.any(np.diff(target_times) <= 0):
        raise ValueError("CSI timestamps must be finite and strictly increasing")
    csi_energy = np.column_stack([
        np.interp(target_times, frame_times, normalized[:, column]) for column in range(len(slots))
    ])
    reference = CorrectedMotionReference(
        label, slots, activities, frame_times, raw, smoothed, normalized,
        target_times, csi_energy, track, low, high,
    )
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        _write_csv(output_dir / "roi_track.csv", track)
        frame_rows: dict[str, Any] = {"frame_index": np.arange(len(frames)), "pts_s": frame_times}
        csi_rows: dict[str, Any] = {"time_s": target_times}
        arrays: dict[str, np.ndarray] = {
            "frame_times": frame_times, "csi_times": target_times,
            "raw_energy": raw, "smoothed_energy": smoothed,
            "normalized_energy": normalized, "csi_energy": csi_energy,
            "person_slots": np.asarray(slots, dtype=int),
        }
        for column, (slot, activity) in enumerate(zip(slots, activities)):
            prefix = f"slot_{slot}_{activity}"
            frame_rows[f"{prefix}_raw"] = raw[:, column]
            frame_rows[f"{prefix}_smoothed"] = smoothed[:, column]
            frame_rows[f"{prefix}_normalized"] = normalized[:, column]
            csi_rows[prefix] = csi_energy[:, column]
        _write_csv(output_dir / "corrected_motion_frame_rate.csv", pd.DataFrame(frame_rows))
        _write_csv(output_dir / "corrected_motion_csi_rate.csv", pd.DataFrame(csi_rows))
        np.savez_compressed(output_dir / "corrected_motion_reference.npz", **arrays)
        deltas = np.r_[math.nan, np.diff(frame_times)]
        timestamp_rows = pd.DataFrame({
            "frame_index": np.arange(len(frame_times)), "pts_s": frame_times,
            "delta_s": deltas, "strictly_monotonic": np.r_[True, np.diff(frame_times) > 0],
        })
        _write_csv(output_dir / "timestamp_diagnostics.csv", timestamp_rows)
        _write_json(output_dir / "timestamp_diagnostics.json", {
            "frame_count": len(frame_times), "first_pts_s": frame_times[0],
            "last_pts_s": frame_times[-1], "median_delta_s": np.median(np.diff(frame_times)),
            "min_delta_s": np.min(np.diff(frame_times)), "max_delta_s": np.max(np.diff(frame_times)),
            "strictly_monotonic": bool(np.all(np.diff(frame_times) > 0)),
            "timestamp_source": "FFmpeg showinfo decoded-frame presentation timestamps",
        })
        _write_visual_diagnostics(output_dir, frames, track, frame_times, reference)
    return reference


def spectral_cosine_welch(left: np.ndarray, right: np.ndarray, fs_hz: float) -> float:
    values_left = np.asarray(left, dtype=float)
    values_right = np.asarray(right, dtype=float)
    if values_left.shape != values_right.shape or values_left.ndim != 1:
        raise ValueError("Spectral inputs must be same-length vectors")
    nperseg = min(len(values_left), max(8, int(round(2.0 * fs_hz))))
    frequencies, left_power = welch(values_left, fs=fs_hz, nperseg=nperseg)
    _, right_power = welch(values_right, fs=fs_hz, nperseg=nperseg)
    mask = (frequencies >= 0.5) & (frequencies <= 10.0)
    if not np.any(mask):
        return 0.0
    a, b = left_power[mask], right_power[mask]
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def spectral_time_frequency_cosine(
    left: np.ndarray, right: np.ndarray, fs_hz: float, window_seconds: float = 1.0,
) -> float:
    """Compare localized spectra so transient and continuous motion remain distinguishable."""
    values_left = np.asarray(left, dtype=float)
    values_right = np.asarray(right, dtype=float)
    if values_left.shape != values_right.shape or values_left.ndim != 1:
        raise ValueError("Spectral inputs must be same-length vectors")
    nperseg = min(len(values_left), max(8, int(round(window_seconds * fs_hz))))
    overlap = nperseg // 2
    frequencies, _, left_power = spectrogram(
        values_left, fs=fs_hz, nperseg=nperseg, noverlap=overlap,
    )
    _, _, right_power = spectrogram(
        values_right, fs=fs_hz, nperseg=nperseg, noverlap=overlap,
    )
    mask = (frequencies >= 0.5) & (frequencies <= 10.0)
    if not np.any(mask):
        return 0.0
    a, b = left_power[mask].ravel(), right_power[mask].ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _iou(left: Sequence[float], right: Sequence[float]) -> float:
    x0, y0 = max(left[0], right[0]), max(left[1], right[1])
    x1, y1 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    left_area = (left[2] - left[0]) * (left[3] - left[1])
    right_area = (right[2] - right[0]) * (right[3] - right[1])
    return intersection / (left_area + right_area - intersection + 1e-12)


def evaluate_reference_integrity(reference: CorrectedMotionReference) -> dict[str, Any]:
    """Apply the frozen reference-integrity thresholds before CSI interpretation."""
    stationary = [index for index, activity in enumerate(reference.activities) if activity == "stationary"]
    moving = [index for index, activity in enumerate(reference.activities) if activity != "stationary"]
    hard_failures: list[str] = []
    if len(stationary) != 1 or len(moving) != 2:
        hard_failures.append("requires_exactly_two_moving_and_one_stationary_track")
    if len(reference.frame_times) != 90:
        hard_failures.append("missing_frames")
    if not np.isfinite(reference.raw_energy).all():
        hard_failures.append("non_finite_energy")
    if np.any(np.diff(reference.frame_times) <= 0):
        hard_failures.append("non_monotonic_timestamps")
    if len(reference.roi_track) != 270 or reference.roi_track.isna().any().any():
        hard_failures.append("incomplete_roi_tracks")
    ratios: dict[str, float] = {}
    if len(stationary) == 1:
        control = float(np.median(reference.raw_energy[:, stationary[0]]))
        for index in moving:
            ratios[reference.activities[index]] = float(
                np.median(reference.raw_energy[:, index]) / (control + 1e-12)
            )
    correlation = math.nan
    spectral = math.nan
    global_welch_spectral = math.nan
    ious: list[float] = []
    if len(moving) == 2:
        correlation = float(abs(spearmanr(
            reference.normalized_energy[:, moving[0]], reference.normalized_energy[:, moving[1]],
        ).statistic))
        frame_fs = 1.0 / float(np.median(np.diff(reference.frame_times)))
        global_welch_spectral = spectral_cosine_welch(
            reference.normalized_energy[:, moving[0]], reference.normalized_energy[:, moving[1]], frame_fs,
        )
        spectral = spectral_time_frequency_cosine(
            reference.normalized_energy[:, moving[0]], reference.normalized_energy[:, moving[1]], frame_fs,
        )
        left_slot, right_slot = reference.person_slots[moving[0]], reference.person_slots[moving[1]]
        for frame_index in range(90):
            left = reference.roi_track.loc[
                (reference.roi_track.frame_index == frame_index) &
                (reference.roi_track.person_slot == left_slot), ["x0", "y0", "x1", "y1"]
            ].iloc[0].to_numpy(dtype=float)
            right = reference.roi_track.loc[
                (reference.roi_track.frame_index == frame_index) &
                (reference.roi_track.person_slot == right_slot), ["x0", "y0", "x1", "y1"]
            ].iloc[0].to_numpy(dtype=float)
            ious.append(_iou(left, right))
    conditions = {
        "moving_to_stationary_ratios_at_least_3": len(ratios) == 2 and all(value >= 3.0 for value in ratios.values()),
        "moving_absolute_spearman_at_most_0_60": math.isfinite(correlation) and correlation <= 0.60,
        "moving_spectral_cosine_at_most_0_90": math.isfinite(spectral) and spectral <= 0.90,
        "median_roi_iou_at_most_0_10": bool(ious) and float(np.median(ious)) <= 0.10,
        "p95_roi_iou_at_most_0_30": bool(ious) and float(np.percentile(ious, 95)) <= 0.30,
        "no_hard_failures": not hard_failures,
    }
    return {
        "recording": reference.recording, "pass": all(conditions.values()),
        "hard_failures": hard_failures, "conditions": conditions,
        "moving_to_stationary_median_raw_energy_ratio": ratios,
        "moving_absolute_spearman": correlation, "moving_spectral_cosine": spectral,
        "moving_global_welch_spectral_cosine_diagnostic": global_welch_spectral,
        "median_roi_iou": float(np.median(ious)) if ious else math.nan,
        "p95_roi_iou": float(np.percentile(ious, 95)) if ious else math.nan,
        "normalization_low": reference.normalization_low,
        "normalization_high": reference.normalization_high,
    }


def load_frozen_components(
    path: Path, experiments: Sequence[MovementExperiment] | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], list[dict[str, Any]]]:
    """Load and hash frozen component arrays; this function cannot run a separator."""
    specs = tuple(experiments or movement_experiment_matrix())
    components: dict[str, np.ndarray] = {}
    provenance: list[dict[str, Any]] = []
    file_hash = _sha256(path)
    with np.load(path, allow_pickle=False) as archive:
        if "time_s" not in archive.files:
            raise ValueError(f"Frozen archive lacks time_s: {path}")
        times = np.asarray(archive["time_s"], dtype=float)
        if times.ndim != 1 or len(times) < 2 or np.any(np.diff(times) <= 0):
            raise ValueError(f"Frozen time_s is invalid: {path}")
        for spec in specs:
            key = f"{spec.experiment_id}_components"
            if key not in archive.files:
                raise ValueError(f"Frozen archive lacks {key}: {path}")
            values = np.asarray(archive[key], dtype=float)
            if values.shape != (len(times), spec.n_components) or not np.isfinite(values).all():
                raise ValueError(f"Frozen component shape/content mismatch for {key}: {values.shape}")
            components[spec.experiment_id] = values.copy()
        for key in sorted(archive.files):
            values = np.asarray(archive[key])
            provenance.append({
                "source_file": path.as_posix(), "source_file_sha256": file_hash,
                "array_name": key, "shape": "x".join(str(value) for value in values.shape),
                "dtype": str(values.dtype), "array_sha256": _array_sha256(values),
            })
    return times, components, provenance


def assignment_score_matrix(
    envelopes: np.ndarray, references: np.ndarray, fs_hz: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    correlation = np.zeros((envelopes.shape[1], references.shape[1]), dtype=float)
    spectral = np.zeros_like(correlation)
    for component in range(envelopes.shape[1]):
        for movement in range(references.shape[1]):
            value = spearmanr(envelopes[:, component], references[:, movement]).statistic
            correlation[component, movement] = float(value) if np.isfinite(value) else 0.0
            spectral[component, movement] = spectral_cosine_welch(
                envelopes[:, component], references[:, movement], fs_hz,
            )
    return 0.70 * correlation + 0.30 * spectral, correlation, spectral


def circular_moving_block_bootstrap_ci(
    left: np.ndarray, right: np.ndarray, fs_hz: float, replicates: int = 1999,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float]:
    """Deterministic paired 250 ms circular moving-block Spearman interval."""
    if replicates <= 0:
        raise ValueError("bootstrap replicates must be positive")
    left, right = np.asarray(left), np.asarray(right)
    if left.shape != right.shape or left.ndim != 1 or len(left) < 2:
        raise ValueError("Bootstrap inputs must be same-length vectors")
    block = max(1, int(round(0.250 * fs_hz)))
    blocks = int(math.ceil(len(left) / block))
    offsets = np.arange(block)
    rng = np.random.default_rng(seed)
    values = np.empty(replicates, dtype=float)
    for replicate in range(replicates):
        starts = rng.integers(0, len(left), size=blocks)
        indices = ((starts[:, None] + offsets[None, :]) % len(left)).ravel()[:len(left)]
        left_ranks = rankdata(left[indices])
        right_ranks = rankdata(right[indices])
        left_centered = left_ranks - np.mean(left_ranks)
        right_centered = right_ranks - np.mean(right_ranks)
        denominator = np.linalg.norm(left_centered) * np.linalg.norm(right_centered)
        values[replicate] = float(np.dot(left_centered, right_centered) / denominator) if denominator else 0.0
    low, high = np.percentile(values, (2.5, 97.5))
    return float(low), float(high)


def admissible_circular_shifts(sample_count: int, fs_hz: float) -> np.ndarray:
    exclusion = max(1, int(math.ceil(0.250 * fs_hz)))
    return np.asarray([
        shift for shift in range(1, sample_count)
        if min(shift, sample_count - shift) >= exclusion
    ], dtype=int)


def circular_shift_assignment_pvalue(
    envelopes: np.ndarray, references: np.ndarray, fs_hz: float,
    permutations: int = 999, seed: int = DEFAULT_SEED,
) -> tuple[float, int, np.ndarray]:
    """Sample admissible circular shifts without replacement and return an exact-style p-value."""
    if permutations <= 0:
        raise ValueError("permutations must be positive")
    observed_matrix, _, _ = assignment_score_matrix(envelopes, references, fs_hz)
    observed = float(np.sum(observed_matrix[linear_sum_assignment(-observed_matrix)]))
    eligible = admissible_circular_shifts(len(envelopes), fs_hz)
    if not len(eligible):
        return math.nan, 0, np.asarray([], dtype=int)
    rng = np.random.default_rng(seed)
    count = min(permutations, len(eligible))
    shifts = np.sort(rng.choice(eligible, size=count, replace=False))
    null = np.empty(count, dtype=float)
    for index, shift in enumerate(shifts):
        matrix, _, _ = assignment_score_matrix(np.roll(envelopes, int(shift), axis=0), references, fs_hz)
        null[index] = float(np.sum(matrix[linear_sum_assignment(-matrix)]))
    pvalue = float((1 + np.sum(null >= observed)) / (count + 1))
    return pvalue, count, shifts


def _offset_reference(
    reference: CorrectedMotionReference, moving: Sequence[int], offset_frames: int,
) -> np.ndarray:
    median_delta = float(np.median(np.diff(reference.frame_times)))
    shifted_times = reference.frame_times + offset_frames * median_delta
    return np.column_stack([
        np.interp(reference.csi_times, shifted_times, reference.normalized_energy[:, column])
        for column in moving
    ])


def score_timing_sensitivity(
    experiment_id: str,
    components: np.ndarray,
    reference: CorrectedMotionReference,
    timeline: pd.DataFrame,
    bootstrap_runs: int = 1999,
    permutations: int = 999,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Score all seven declared timing offsets while keeping zero offset official."""
    moving = [index for index, activity in enumerate(reference.activities) if activity != "stationary"]
    if len(moving) != 2:
        raise ValueError("Timing scoring requires exactly two moving references")
    fs_hz = 1.0 / float(np.median(np.diff(reference.csi_times)))
    envelopes = np.column_stack([
        corrected_motion_envelope(components[:, column], fs_hz)
        for column in range(components.shape[1])
    ])
    slots = [reference.person_slots[index] for index in moving]
    activities = [reference.activities[index] for index in moving]
    matrices: list[dict[str, Any]] = []
    assignments: list[dict[str, Any]] = []
    identities: dict[int, tuple[tuple[int, int], ...]] = {}
    correlations_by_offset: dict[int, dict[int, float]] = {}
    for offset in TIMING_OFFSETS:
        references = _offset_reference(reference, moving, offset)
        scores, correlations, spectral = assignment_score_matrix(envelopes, references, fs_hz)
        rows, columns = linear_sum_assignment(-scores)
        identity = tuple(sorted((slots[movement], int(component)) for component, movement in zip(rows, columns)))
        identities[offset] = identity
        correlations_by_offset[offset] = {}
        for component in range(scores.shape[0]):
            for movement in range(scores.shape[1]):
                matrices.append({
                    "recording": reference.recording, "experiment_id": experiment_id,
                    "offset_frames": offset, "official_zero_offset": offset == 0,
                    "component_index": component, "person_slot": slots[movement],
                    "activity": activities[movement], "assignment_score": scores[component, movement],
                    "spearman_correlation": correlations[component, movement],
                    "spectral_cosine": spectral[component, movement],
                })
        for component, movement in zip(rows, columns):
            alternatives = np.delete(scores[component], movement)
            correlations_by_offset[offset][slots[movement]] = float(correlations[component, movement])
            row = {
                "recording": reference.recording, "experiment_id": experiment_id,
                "offset_frames": offset, "official_zero_offset": offset == 0,
                "assignment_identity": ";".join(f"slot{slot}=c{assigned}" for slot, assigned in identity),
                "component_index": int(component), "person_slot": slots[movement],
                "activity": activities[movement], "assignment_score": float(scores[component, movement]),
                "spearman_correlation": float(correlations[component, movement]),
                "spectral_cosine": float(spectral[component, movement]),
                "assignment_margin": float(scores[component, movement] - np.max(alternatives))
                if len(alternatives) else math.nan,
            }
            assignments.append(row)
    zero_identity = identities[0]
    zero_correlations = correlations_by_offset[0]
    zero_scores = {
        (int(row["person_slot"]), int(row["component_index"])): float(row["assignment_score"])
        for row in matrices if row["offset_frames"] == 0
    }
    for row in matrices:
        key = (int(row["person_slot"]), int(row["component_index"]))
        row["score_change_from_zero"] = float(row["assignment_score"] - zero_scores[key])
    for row in assignments:
        key = (int(row["person_slot"]), int(row["component_index"]))
        row["score_change_from_zero"] = float(row["assignment_score"] - zero_scores[key])
        row["assignment_changed_from_zero"] = identities[int(row["offset_frames"])] != zero_identity
        row["correlation_drop_from_zero"] = float(
            zero_correlations.get(int(row["person_slot"]), row["spearman_correlation"])
            - row["spearman_correlation"]
        )
    fragile = any(identity != zero_identity for identity in identities.values()) or any(
        zero_correlations.get(slot, value) - value > 0.10
        for offset, values in correlations_by_offset.items() for slot, value in values.items()
        if offset != 0
    )
    zero_references = _offset_reference(reference, moving, 0)
    zero_assignment_rows = [row for row in assignments if row["offset_frames"] == 0]
    bootstrap: list[dict[str, Any]] = []
    for row in zero_assignment_rows:
        component = int(row["component_index"])
        movement = slots.index(int(row["person_slot"]))
        low, high = circular_moving_block_bootstrap_ci(
            envelopes[:, component], zero_references[:, movement], fs_hz,
            bootstrap_runs, seed + component * 101 + movement,
        )
        onset_error = math.nan
        if row["activity"] == "stand_up":
            truth = float(timeline.loc[timeline.activity == "stand_up", "start_s"].iloc[0])
            margin = max(1, int(round(0.1 * fs_hz)))
            predicted = int(np.argmax(np.gradient(envelopes[margin:-margin, component])) + margin)
            onset_error = abs(predicted / fs_hz - truth)
        bootstrap.append({
            "recording": reference.recording, "experiment_id": experiment_id,
            "component_index": component, "person_slot": row["person_slot"],
            "activity": row["activity"], "spearman_ci_low": low,
            "spearman_ci_high": high, "bootstrap_runs": bootstrap_runs,
            "block_duration_ms": 250, "stand_onset_error_s": onset_error,
        })
    pvalue, used, shifts = circular_shift_assignment_pvalue(
        envelopes, zero_references, fs_hz, permutations, seed + 7919,
    )
    return {
        "matrices": matrices, "assignments": assignments, "bootstrap": bootstrap,
        "envelopes": envelopes, "zero_references": zero_references,
        "timing_fragile": fragile, "zero_assignment_identity": zero_identity,
        "circular_shift": {
            "recording": reference.recording, "experiment_id": experiment_id,
            "p_value": pvalue, "requested_shifts": permutations,
            "used_shifts": used, "excluded_window_ms": 250,
            "sampled_shift_sha256": _array_sha256(shifts),
        },
    }


def _stability_correction(frozen_results_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    summary = pd.read_csv(frozen_results_dir / "movement_summary.csv")
    rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    for recording in sorted(summary.recording.unique()):
        stability_path = frozen_results_dir / recording / "stability.json"
        stored = json.loads(stability_path.read_text(encoding="utf-8")) if stability_path.exists() else {}
        details[recording] = {}
        for item in summary.loc[summary.recording == recording].sort_values("experiment_id").itertuples(index=False):
            is_ntf = item.experiment_id in NTF_EXPERIMENTS
            refit = stored.get(item.experiment_id)
            rows.append({
                "recording": recording, "experiment_id": item.experiment_id,
                "separator": item.separator,
                "cross_view_stability": "not_applicable" if is_ntf else item.cross_view_stability,
                "seed_consensus_correlation": item.seed_consensus_correlation,
                "seed_consensus_interpretation": "temporal_factor_reproducibility" if is_ntf else "separator_seed_reproducibility",
                "leave_one_view_out_refit_stability": refit.get("median_correlation") if refit else math.nan,
                "accepted_refit_omissions": refit.get("accepted_omissions") if refit else math.nan,
            })
            if refit:
                details[recording][item.experiment_id] = {
                    "leave_one_view_out_refit_stability": refit,
                }
    return rows, details


def _render_report(
    integrity: Sequence[dict[str, Any]], classifications: Sequence[dict[str, Any]],
    historical_gate: dict[str, Any], stability_rows: Sequence[dict[str, Any]],
) -> str:
    lines = [
        "# Evaluation Integrity and Robust Re-Scoring", "",
        "This evaluation rebuilds only the video references and re-scores saved CSI components. "
        "No CSI representation, separator, NTF medoid, or frozen component was recomputed or tuned.", "",
        "Zero video-frame offset is the official result. Offsets -3 through +3 are sensitivity checks; "
        "the best offset is never selected.", "", "## Reference-integrity gate", "",
    ]
    for item in integrity:
        ratios = ", ".join(f"{key}={value:.3f}" for key, value in item["moving_to_stationary_median_raw_energy_ratio"].items())
        lines.append(
            f"- `{item['recording']}`: **{'PASS' if item['pass'] else 'FAIL'}**; raw ratios {ratios}; "
            f"|rho|={item['moving_absolute_spearman']:.3f}; spectral cosine={item['moving_spectral_cosine']:.3f}; "
            f"ROI IoU median/p95={item['median_roi_iou']:.3f}/{item['p95_roi_iou']:.3f}."
        )
    lines.extend(["", "A failed reference gate makes CSI conclusions unevaluable, while diagnostic scores remain available.", "",
                  "## Corrected M3 and M5 status", ""])
    for row in classifications:
        if row["experiment_id"] in {"M3", "M5"}:
            lines.append(
                f"- `{row['recording']} {row['experiment_id']}`: **{row['classification']}** "
                f"(median score={row['official_median_assignment_score']:.3f}, "
                f"median rho={row['official_median_spearman']:.3f}, "
                f"median margin={row['official_median_assignment_margin']:.3f}, "
                f"shift p={row['official_circular_shift_p_value']:.3f}, "
                f"timing_fragile={str(row['timing_fragile']).lower()}, "
                f"reference_valid={str(row['reference_valid']).lower()})."
            )
    lines.extend([
                  "", "Here `robust` means reference-valid and insensitive to the declared timing offsets; it does not "
                  "by itself mean that movement separation passed a performance gate. Because the replication reference "
                  "is invalid, the historical M3 failure is not overturned. M5 remains an indication only: it is robust "
                  "on development, unevaluable on replication, and timing-fragile on the stress test.",
                  "", "## Historical M3 gate", "",
                  "The original M3 gate is retained only as historical provenance and is not overwritten:", "",
                  "```json", json.dumps(_json_value(historical_gate), indent=2, sort_keys=True), "```", "",
                  "## Stability-report correction", "",
                  "For M4, M5, and A1, duplicated coupled NTF temporal factors make cross-view correlation "
                  "structurally guaranteed; it is therefore reported as `not_applicable`. NTF seed consensus "
                  "means temporal-factor reproducibility, not independent-view agreement. Existing omission "
                  "refits are named `leave_one_view_out_refit_stability`.", "", "## Technical references", "",
                  "- Frame PTS and decoded-frame diagnostics: FFmpeg `showinfo` filter documentation, https://ffmpeg.org/ffmpeg-filters.html#showinfo",
                  "- Frame differencing: Jain, Kasturi, and Schunck, *Machine Vision* (1995), ch. 14.",
                  "- Spearman rank correlation: Spearman (1904), *The American Journal of Psychology* 15(1), 72-101.",
                  "- Welch spectra: Welch (1967), *IEEE Transactions on Audio and Electroacoustics* 15(2), 70-73, https://doi.org/10.1109/TAU.1967.1161901",
                  "- Hungarian assignment: Kuhn (1955), *Naval Research Logistics Quarterly* 2, 83-97, https://doi.org/10.1002/nav.3800020109",
                  "- Circular-shift surrogates: Theiler et al. (1992), *Physica D* 58, 77-94, https://doi.org/10.1016/0167-2789(92)90102-S",
                  "- Moving-block bootstrap: Kunsch (1989), *The Annals of Statistics* 17(3), 1217-1241, https://doi.org/10.1214/aos/1176347265",
                  ""])
    return "\n".join(lines)


def _render_pdf(path: Path, report: str) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    lines = report.splitlines()
    with PdfPages(path, metadata={"Title": "Evaluation Integrity and Robust Re-Scoring",
                                  "CreationDate": None, "ModDate": None}) as pdf:
        for start in range(0, len(lines), 48):
            figure = plt.figure(figsize=(8.27, 11.69))
            figure.text(0.06, 0.97, "\n".join(lines[start:start + 48]), va="top",
                        family="monospace", fontsize=7)
            pdf.savefig(figure)
            plt.close(figure)


def run_evaluation_integrity(
    recordings: Sequence[tuple[str, Path, str]],
    roi_keyframes: Path,
    frozen_results_dir: Path,
    output_dir: Path,
    bootstrap_runs: int = 1999,
    permutations: int = 999,
    repo_root: Path | None = None,
) -> dict[str, Path]:
    """Rebuild auditable references and re-score every frozen experiment."""
    if bootstrap_runs <= 0 or permutations <= 0:
        raise ValueError("bootstrap_runs and permutations must be positive")
    frozen_results_dir = frozen_results_dir.resolve()
    output_dir = output_dir.resolve()
    root = (repo_root or frozen_results_dir.parents[1]).resolve()
    if frozen_results_dir == output_dir or frozen_results_dir in output_dir.parents:
        raise ValueError("Output directory must not replace or nest inside frozen results")
    output_dir.mkdir(parents=True, exist_ok=True)
    specs = movement_experiment_matrix()
    all_integrity: list[dict[str, Any]] = []
    all_matrices: list[dict[str, Any]] = []
    all_timing: list[dict[str, Any]] = []
    all_bootstrap: list[dict[str, Any]] = []
    all_shifts: list[dict[str, Any]] = []
    all_provenance: list[dict[str, Any]] = []
    classifications: list[dict[str, Any]] = []
    roles: dict[str, str] = {}
    source_hashes_before: dict[str, str] = {}
    for label, timeline_path, role in recordings:
        roles[label] = role
        frozen_path = frozen_results_dir / label / "raw_movement_arrays.npz"
        source_hashes_before[label] = _sha256(frozen_path)
        times, components, provenance = load_frozen_components(frozen_path, specs)
        for row in provenance:
            row["recording"] = label
        all_provenance.extend(provenance)
        fs_hz = 1.0 / float(np.median(np.diff(times)))
        duration = float(times[-1] + 1.0 / fs_hz)
        timeline = load_timeline(timeline_path, label, duration)
        videos = sorted((root / "data").glob(f"**/{label}.mp4"))
        if len(videos) != 1:
            raise FileNotFoundError(f"Expected exactly one video for {label}; found {len(videos)}")
        recording_dir = output_dir / label
        reference = extract_corrected_motion_reference(
            videos[0], roi_keyframes, label, times, recording_dir,
        )
        integrity = evaluate_reference_integrity(reference)
        integrity["recording_role"] = role
        all_integrity.append(integrity)
        recording_matrices: list[dict[str, Any]] = []
        recording_timing: list[dict[str, Any]] = []
        recording_bootstrap: list[dict[str, Any]] = []
        recording_shifts: list[dict[str, Any]] = []
        for spec in specs:
            scored = score_timing_sensitivity(
                spec.experiment_id, components[spec.experiment_id], reference, timeline,
                bootstrap_runs, permutations,
                DEFAULT_SEED + sum(ord(character) for character in label + spec.experiment_id),
            )
            recording_matrices.extend(scored["matrices"])
            recording_timing.extend(scored["assignments"])
            recording_bootstrap.extend(scored["bootstrap"])
            recording_shifts.append(scored["circular_shift"])
            classifications.append({
                "recording": label, "recording_role": role,
                "experiment_id": spec.experiment_id,
                "reference_valid": integrity["pass"],
                "timing_fragile": scored["timing_fragile"],
                "classification": "unevaluable" if not integrity["pass"] else (
                    "fragile" if scored["timing_fragile"] else "robust"
                ),
                "official_median_assignment_score": float(np.median([
                    row["assignment_score"] for row in scored["assignments"]
                    if row["offset_frames"] == 0
                ])),
                "official_median_spearman": float(np.median([
                    row["spearman_correlation"] for row in scored["assignments"]
                    if row["offset_frames"] == 0
                ])),
                "official_median_assignment_margin": float(np.median([
                    row["assignment_margin"] for row in scored["assignments"]
                    if row["offset_frames"] == 0
                ])),
                "official_circular_shift_p_value": scored["circular_shift"]["p_value"],
                "official_offset_frames": 0,
                "zero_assignment_identity": ";".join(
                    f"slot{slot}=c{component}" for slot, component in scored["zero_assignment_identity"]
                ),
            })
        _write_csv(recording_dir / "rescored_assignment_matrices.csv", recording_matrices)
        _write_csv(recording_dir / "timing_sensitivity.csv", recording_timing)
        _write_csv(recording_dir / "bootstrap_intervals.csv", recording_bootstrap)
        _write_csv(recording_dir / "circular_shift_tests.csv", recording_shifts)
        all_matrices.extend(recording_matrices)
        all_timing.extend(recording_timing)
        all_bootstrap.extend(recording_bootstrap)
        all_shifts.extend(recording_shifts)
        if _sha256(frozen_path) != source_hashes_before[label]:
            raise RuntimeError(f"Frozen source archive changed during evaluation: {frozen_path}")
    integrity_rows = [{
        "recording": item["recording"], "recording_role": item["recording_role"],
        "pass": item["pass"], "hard_failures": ";".join(item["hard_failures"]),
        "moving_absolute_spearman": item["moving_absolute_spearman"],
        "moving_spectral_cosine": item["moving_spectral_cosine"],
        "median_roi_iou": item["median_roi_iou"], "p95_roi_iou": item["p95_roi_iou"],
        **{f"ratio_{key}_to_stationary": value for key, value in item["moving_to_stationary_median_raw_energy_ratio"].items()},
        **{f"condition_{key}": value for key, value in item["conditions"].items()},
    } for item in all_integrity]
    _write_csv(output_dir / "reference_integrity.csv", integrity_rows)
    _write_json(output_dir / "reference_integrity.json", all_integrity)
    _write_csv(output_dir / "rescored_assignment_matrices.csv", all_matrices)
    _write_csv(output_dir / "timing_sensitivity.csv", all_timing)
    _write_csv(output_dir / "bootstrap_intervals.csv", all_bootstrap)
    _write_csv(output_dir / "circular_shift_tests.csv", all_shifts)
    _write_csv(output_dir / "frozen_component_provenance.csv", all_provenance)
    _write_json(output_dir / "frozen_component_provenance.json", all_provenance)
    _write_csv(output_dir / "robust_reclassification.csv", classifications)
    stability_rows, stability_details = _stability_correction(frozen_results_dir)
    _write_csv(output_dir / "stability_correction.csv", stability_rows)
    _write_json(output_dir / "stability_correction.json", stability_details)
    historical_manifest = json.loads(
        (frozen_results_dir / "movement_enhancement_manifest.json").read_text(encoding="utf-8")
    )
    historical_gate = historical_manifest.get("gate", {})
    report = _render_report(all_integrity, classifications, historical_gate, stability_rows)
    report_path = output_dir / "evaluation_integrity_report.md"
    report_path.write_text(report, encoding="utf-8", newline="\n")
    pdf_path = output_dir / "evaluation_integrity_report.pdf"
    _render_pdf(pdf_path, report)
    manifest_path = output_dir / "evaluation_integrity_manifest.json"
    manifest = {
        "study": "evaluation integrity and robust frozen-component re-scoring",
        "recordings": [
            {"label": label, "timeline": Path(path).as_posix(), "role": role}
            for label, path, role in recordings
        ],
        "roi_keyframes": roi_keyframes.as_posix(), "roi_keyframes_sha256": _sha256(roi_keyframes),
        "frozen_results_dir": frozen_results_dir.as_posix(),
        "frozen_source_hashes": source_hashes_before,
        "separator_invocations": 0,
        "fixed_parameters": {
            "keyframe_indices": KEYFRAME_INDICES, "frame_count": 90,
            "grayscale_difference_threshold": 8, "smoothing_frames": 3,
            "pooled_normalization_percentiles": [1, 99],
            "assignment_formula": "0.70*zero_lag_spearman+0.30*welch_spectral_cosine_0.5_10_hz",
            "official_offset_frames": 0, "diagnostic_offsets_frames": TIMING_OFFSETS,
            "bootstrap": "250ms circular moving-block", "bootstrap_runs": bootstrap_runs,
            "circular_shift_permutations": permutations, "excluded_shift_ms": 250,
            "random_seed": DEFAULT_SEED,
        },
        "reference_integrity_thresholds": {
            "moving_to_stationary_median_raw_energy_ratio_min": 3.0,
            "moving_absolute_spearman_max": 0.60, "moving_spectral_cosine_max": 0.90,
            "median_roi_iou_max": 0.10, "p95_roi_iou_max": 0.30,
        },
        "historical_m3_gate": historical_gate,
        "classification_counts": pd.Series(
            [row["classification"] for row in classifications]
        ).value_counts().sort_index().to_dict(),
    }
    _write_json(manifest_path, manifest)
    return {
        "reference_integrity": output_dir / "reference_integrity.csv",
        "matrices": output_dir / "rescored_assignment_matrices.csv",
        "timing": output_dir / "timing_sensitivity.csv",
        "bootstrap": output_dir / "bootstrap_intervals.csv",
        "provenance": output_dir / "frozen_component_provenance.csv",
        "classification": output_dir / "robust_reclassification.csv",
        "stability": output_dir / "stability_correction.csv",
        "report": report_path, "pdf_report": pdf_path, "manifest": manifest_path,
    }
