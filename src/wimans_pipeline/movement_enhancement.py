from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import imageio.v3 as iio
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.signal import periodogram
from scipy.stats import combine_pvalues, spearmanr

from .enhanced_pilot import (
    ComplexDataset,
    SeparationResult,
    _prepare_views,
    corrected_motion_envelope,
    extract_feature_views,
    load_complex_dataset,
    quality_select_view,
    reflected_sos_filter,
    separate_fastica_views,
    separate_iva_views,
    separate_sobi_views,
    write_csv,
)
from .multiuser_pilot import align_components, lag_samples, lagged_dependence, load_timeline, standardize_components

VIDEO_FPS = 30_000 / 1_001
MOTION_BANDS = ((0.5, 1.5), (1.5, 3.0), (3.0, 5.0), (5.0, 7.5), (7.5, 10.0))
DEFAULT_SEED = 20260722


@dataclass(frozen=True)
class VideoROI:
    recording: str
    person_slot: int
    activity: str
    x0: float
    y0: float
    x1: float
    y1: float
    notes: str = ""


@dataclass(frozen=True)
class VideoMotionReference:
    recording: str
    person_slots: tuple[int, ...]
    activities: tuple[str, ...]
    frame_times: np.ndarray
    raw_energy: np.ndarray
    processed_energy: np.ndarray
    csi_times: np.ndarray
    csi_energy: np.ndarray


@dataclass(frozen=True)
class MovementExperiment:
    experiment_id: str
    representation: str
    separator: str
    n_components: int
    role: str


def movement_experiment_matrix() -> tuple[MovementExperiment, ...]:
    """Return the frozen, label-blind movement experiment matrix."""
    return (
        MovementExperiment("B0", "amplitude", "sobi", 3, "Baseline"),
        MovementExperiment("B1", "rx_ratio", "iva_g", 3, "Current best reference"),
        MovementExperiment("B2", "amplitude", "fastica", 3, "Baseline"),
        MovementExperiment("M1", "rx_ratio", "iva_g", 2, "Rank ablation"),
        MovementExperiment("M2", "rx_ratio", "iva_l_sos", 2, "Distribution ablation"),
        MovementExperiment("M3", "rx_ratio_motion", "iva_l_sos", 2, "Primary enhancement"),
        MovementExperiment("M4", "rx_ratio", "ntf", 2, "Structural comparison"),
        MovementExperiment("M5", "rx_ratio_motion", "ntf", 2, "Secondary enhancement"),
        MovementExperiment("A1", "amplitude_phase", "ntf", 2, "Representation ablation"),
    )


def load_video_rois(path: Path, recording: str | None = None) -> list[VideoROI]:
    required = ("recording", "person_slot", "activity", "x0", "y0", "x1", "y1", "notes")
    frame = pd.read_csv(path)
    if tuple(frame.columns) != required:
        raise ValueError(f"ROI columns must be exactly {required}")
    if recording is not None:
        frame = frame.loc[frame["recording"] == recording]
    rows: list[VideoROI] = []
    for row in frame.itertuples(index=False):
        roi = VideoROI(
            str(row.recording), int(row.person_slot), str(row.activity),
            float(row.x0), float(row.y0), float(row.x1), float(row.y1), str(row.notes),
        )
        if not (0 <= roi.x0 < roi.x1 <= 1 and 0 <= roi.y0 < roi.y1 <= 1):
            raise ValueError(f"Invalid normalized ROI for {roi.recording} slot {roi.person_slot}")
        rows.append(roi)
    if not rows:
        raise ValueError(f"No ROI rows found for {recording or path}")
    keys = [(row.recording, row.person_slot) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Each recording/person_slot must have exactly one path-covering ROI")
    return rows


def _gray(frame: np.ndarray) -> np.ndarray:
    values = np.asarray(frame, dtype=np.float32)
    if values.ndim == 2:
        return values
    return values[..., :3] @ np.asarray((0.2126, 0.7152, 0.0722), dtype=np.float32)


def _save_roi_overlay(path: Path, frame: np.ndarray, rois: Sequence[VideoROI]) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    height, width = frame.shape[:2]
    fig, axis = plt.subplots(figsize=(10, 6))
    axis.imshow(frame)
    colors = ("#d73027", "#4575b4", "#1a9850")
    for index, roi in enumerate(rois):
        color = colors[index % len(colors)]
        axis.add_patch(Rectangle(
            (roi.x0 * width, roi.y0 * height), (roi.x1 - roi.x0) * width,
            (roi.y1 - roi.y0) * height, fill=False, linewidth=2.5, color=color,
        ))
        axis.text(roi.x0 * width, roi.y0 * height, f"slot {roi.person_slot}: {roi.activity}",
                  color="white", bbox={"facecolor": color, "alpha": 0.8, "pad": 2})
    axis.set_axis_off()
    axis.set_title(f"{rois[0].recording}: fixed path-covering video ROIs")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def extract_video_motion_reference(
    video_path: Path,
    roi_config: Path | Sequence[VideoROI],
    recording: str | None = None,
    csi_times: np.ndarray | None = None,
    output_dir: Path | None = None,
    fps: float = VIDEO_FPS,
    threshold: float = 8.0,
    smooth_ms: int = 100,
) -> VideoMotionReference:
    """Decode a clip and produce thresholded fixed-ROI frame-difference motion traces."""
    label = recording or video_path.stem
    rois = load_video_rois(roi_config, label) if isinstance(roi_config, (str, Path)) else list(roi_config)
    frames = list(iio.imiter(video_path, plugin="FFMPEG"))
    if len(frames) < 2:
        raise ValueError(f"Video contains fewer than two frames: {video_path}")
    height, width = frames[0].shape[:2]
    bounds = [
        (max(0, int(roi.x0 * width)), max(0, int(roi.y0 * height)),
         min(width, int(math.ceil(roi.x1 * width))), min(height, int(math.ceil(roi.y1 * height))))
        for roi in rois
    ]
    raw = np.zeros((len(frames), len(rois)), dtype=float)
    previous = _gray(frames[0])
    for frame_index, frame in enumerate(frames[1:], start=1):
        current = _gray(frame)
        difference = np.abs(current - previous)
        for roi_index, (x0, y0, x1, y1) in enumerate(bounds):
            region = difference[y0:y1, x0:x1]
            excess = np.maximum(region - threshold, 0.0)
            raw[frame_index, roi_index] = float(np.mean(excess * excess) / (255.0**2))
        previous = current
    window = max(1, int(round(fps * smooth_ms / 1000.0)))
    smoothed = uniform_filter1d(raw, size=window, axis=0, mode="nearest")
    processed = np.zeros_like(smoothed)
    for column in range(smoothed.shape[1]):
        low, high = np.percentile(smoothed[:, column], (1, 99))
        processed[:, column] = np.clip((smoothed[:, column] - low) / (high - low + 1e-12), 0, 1)
    frame_times = np.arange(len(frames), dtype=float) / fps
    target_times = frame_times if csi_times is None else np.asarray(csi_times, dtype=float)
    interpolated = np.column_stack([
        np.interp(target_times, frame_times, processed[:, column]) for column in range(processed.shape[1])
    ])
    reference = VideoMotionReference(
        label, tuple(roi.person_slot for roi in rois), tuple(roi.activity for roi in rois),
        frame_times, raw, processed, target_times, interpolated,
    )
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        raw_frame: dict[str, Any] = {"time_s": frame_times}
        csi_frame: dict[str, Any] = {"time_s": target_times}
        arrays: dict[str, np.ndarray] = {"frame_times": frame_times, "csi_times": target_times}
        for index, roi in enumerate(rois):
            prefix = f"slot_{roi.person_slot}_{roi.activity}"
            raw_frame[f"{prefix}_raw"] = raw[:, index]
            raw_frame[f"{prefix}_processed"] = processed[:, index]
            csi_frame[prefix] = interpolated[:, index]
            arrays[f"{prefix}_raw"] = raw[:, index]
            arrays[f"{prefix}_processed"] = processed[:, index]
            arrays[f"{prefix}_csi"] = interpolated[:, index]
        pd.DataFrame(raw_frame).to_csv(output_dir / "video_motion_frame_rate.csv", index=False)
        pd.DataFrame(csi_frame).to_csv(output_dir / "video_motion_csi_rate.csv", index=False)
        np.savez_compressed(output_dir / "video_motion_reference.npz", **arrays)
        _save_roi_overlay(output_dir / "video_roi_overlay.png", frames[0], rois)
    return reference


def build_motion_energy_tensor(
    views: Sequence[np.ndarray], fs_hz: float, bands: Sequence[tuple[float, float]] = MOTION_BANDS
) -> np.ndarray:
    if not views:
        raise ValueError("At least one view is required")
    tensor = np.empty((views[0].shape[0], len(bands), len(views)), dtype=float)
    window = max(1, int(round(0.1 * fs_hz)))
    for view_index, view in enumerate(views):
        for band_index, (low, high) in enumerate(bands):
            filtered = reflected_sos_filter(np.asarray(view, dtype=float), fs_hz, low, high)
            tensor[:, band_index, view_index] = uniform_filter1d(
                np.mean(filtered * filtered, axis=1), size=window, mode="reflect"
            )
    scale = np.percentile(tensor, 99, axis=0, keepdims=True)
    return np.maximum(tensor / (scale + 1e-12), 0.0)


def _cp_mu(tensor: np.ndarray, rank: int, seed: int, max_iter: int, tol: float) -> tuple[list[np.ndarray], float, int]:
    rng = np.random.default_rng(seed)
    factors = [rng.random((size, rank)) + 0.1 for size in tensor.shape]
    eps = 1e-12
    previous = math.inf
    for iteration in range(1, max_iter + 1):
        a, b, c = factors
        a *= np.einsum("tbv,br,vr->tr", tensor, b, c) / (a @ ((b.T @ b) * (c.T @ c)) + eps)
        b *= np.einsum("tbv,tr,vr->br", tensor, a, c) / (b @ ((a.T @ a) * (c.T @ c)) + eps)
        c *= np.einsum("tbv,tr,br->vr", tensor, a, b) / (c @ ((a.T @ a) * (b.T @ b)) + eps)
        for component in range(rank):
            bnorm = np.linalg.norm(b[:, component]) + eps
            cnorm = np.linalg.norm(c[:, component]) + eps
            b[:, component] /= bnorm
            c[:, component] /= cnorm
            a[:, component] *= bnorm * cnorm
        if iteration % 10 == 0 or iteration == max_iter:
            residual = tensor - np.einsum("tr,br,vr->tbv", a, b, c)
            loss = float(np.linalg.norm(residual) / (np.linalg.norm(tensor) + eps))
            if previous - loss >= 0 and previous - loss < tol:
                return factors, loss, iteration
            previous = loss
    return factors, previous, max_iter


def _factor_similarity(left: np.ndarray, right: np.ndarray) -> float:
    correlation = np.abs(np.corrcoef(standardize_components(left).T, standardize_components(right).T)[:left.shape[1], left.shape[1]:])
    rows, columns = linear_sum_assignment(-correlation)
    return float(np.median(correlation[rows, columns]))


def reproducible_medoid_index(similarity: np.ndarray) -> int:
    values = np.asarray(similarity, dtype=float)
    if values.ndim != 2 or values.shape[0] != values.shape[1] or not len(values):
        raise ValueError("similarity must be a non-empty square matrix")
    return int(np.argmax(np.mean(values, axis=1)))


def separate_ntf_views(
    views: Sequence[np.ndarray],
    fs_hz: float,
    n_components: int = 2,
    runs: int = 20,
    seed: int = DEFAULT_SEED,
    max_iter: int = 300,
    tol: float = 1e-6,
) -> SeparationResult:
    """Separate a time x motion-band x view energy tensor with nonnegative CP updates."""
    if n_components <= 0 or runs <= 0:
        raise ValueError("n_components and runs must be positive")
    tensor = build_motion_energy_tensor(views, fs_hz)
    solutions, losses, iterations = [], [], []
    for run in range(runs):
        factors, loss, count = _cp_mu(tensor, n_components, seed + run, max_iter, tol)
        solutions.append(factors)
        losses.append(loss)
        iterations.append(count)
    similarity = np.eye(runs)
    for left in range(runs):
        for right in range(left + 1, runs):
            similarity[left, right] = similarity[right, left] = _factor_similarity(
                solutions[left][0], solutions[right][0]
            )
    medoid = reproducible_medoid_index(similarity)
    a, b, c = solutions[medoid]
    components = standardize_components(a)
    view_components = np.repeat(components[:, :, None], len(views), axis=2)
    peers = np.delete(similarity[medoid], medoid)
    return SeparationResult(
        components=components,
        view_components=view_components,
        convergence={
            "converged": iterations[medoid] < max_iter,
            "runs": runs,
            "iterations": iterations[medoid],
            "selected_seed": seed + medoid,
            "relative_loss": losses[medoid],
            "seed_consensus_correlation": float(np.median(peers)) if len(peers) else 1.0,
            "seed_consensus_interpretation": "temporal_factor_reproducibility",
            "band_factors": b.tolist(),
            "view_factors": c.tolist(),
        },
        reconstruction_error=losses[medoid],
        # The coupled CP model repeats one temporal factor matrix across views.
        # Correlating those duplicates is structurally guaranteed and is not an
        # independent-view stability statistic.
        median_view_correlation=math.nan,
    )


def spectral_cosine(left: np.ndarray, right: np.ndarray, fs_hz: float) -> float:
    frequencies, left_power = periodogram(left, fs=fs_hz)
    _, right_power = periodogram(right, fs=fs_hz)
    mask = (frequencies >= 0.5) & (frequencies <= 10.0)
    a, b = left_power[mask], right_power[mask]
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def assignment_score_matrix(envelopes: np.ndarray, references: np.ndarray, fs_hz: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    correlation = np.zeros((envelopes.shape[1], references.shape[1]))
    spectral = np.zeros_like(correlation)
    for component in range(envelopes.shape[1]):
        for movement in range(references.shape[1]):
            value = spearmanr(envelopes[:, component], references[:, movement]).statistic
            correlation[component, movement] = float(value) if np.isfinite(value) else 0.0
            spectral[component, movement] = spectral_cosine(envelopes[:, component], references[:, movement], fs_hz)
    return 0.70 * correlation + 0.30 * spectral, correlation, spectral


def _block_bootstrap_ci(left: np.ndarray, right: np.ndarray, fs_hz: float, seed: int, samples: int = 399) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    block = max(2, int(round(0.25 * fs_hz)))
    values = []
    for _ in range(samples):
        indices: list[int] = []
        while len(indices) < len(left):
            start = int(rng.integers(0, max(1, len(left) - block + 1)))
            indices.extend(range(start, min(start + block, len(left))))
        chosen = np.asarray(indices[:len(left)])
        value = spearmanr(left[chosen], right[chosen]).statistic
        values.append(float(value) if np.isfinite(value) else 0.0)
    return tuple(float(value) for value in np.percentile(values, (2.5, 97.5)))


def assign_movements(
    components: np.ndarray,
    references: np.ndarray,
    person_slots: Sequence[int],
    activities: Sequence[str],
    fs_hz: float,
    timeline: pd.DataFrame,
    seed: int = DEFAULT_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], np.ndarray]:
    envelopes = np.column_stack([corrected_motion_envelope(components[:, column], fs_hz) for column in range(components.shape[1])])
    scores, correlations, spectral = assignment_score_matrix(envelopes, references, fs_hz)
    rows, columns = linear_sum_assignment(-scores)
    assignments: list[dict[str, Any]] = []
    for component, movement in zip(rows, columns):
        alternatives = np.delete(scores[component], movement)
        ci_low, ci_high = _block_bootstrap_ci(envelopes[:, component], references[:, movement], fs_hz, seed + int(component))
        onset_error = math.nan
        if activities[movement] == "stand_up":
            truth = float(timeline.loc[timeline["activity"] == "stand_up", "start_s"].iloc[0])
            margin = max(1, int(round(0.1 * fs_hz)))
            predicted = int(np.argmax(np.gradient(envelopes[margin:-margin, component])) + margin)
            onset_error = abs(predicted / fs_hz - truth)
        assignments.append({
            "component_index": int(component), "person_slot": int(person_slots[movement]),
            "activity": activities[movement], "assignment_score": float(scores[component, movement]),
            "spearman_correlation": float(correlations[component, movement]),
            "spectral_cosine": float(spectral[component, movement]),
            "assignment_margin": float(scores[component, movement] - np.max(alternatives)) if len(alternatives) else math.nan,
            "spearman_ci_low": ci_low, "spearman_ci_high": ci_high, "stand_onset_error_s": onset_error,
        })
    matrix_rows = [
        {"component_index": component, "person_slot": int(person_slots[movement]), "activity": activities[movement],
         "assignment_score": scores[component, movement], "spearman_correlation": correlations[component, movement],
         "spectral_cosine": spectral[component, movement]}
        for component in range(scores.shape[0]) for movement in range(scores.shape[1])
    ]
    return assignments, matrix_rows, envelopes


def circular_shift_assignment_pvalue(
    envelopes: np.ndarray, references: np.ndarray, fs_hz: float, permutations: int = 199, seed: int = DEFAULT_SEED
) -> float:
    observed_matrix, _, _ = assignment_score_matrix(envelopes, references, fs_hz)
    observed = float(np.sum(observed_matrix[linear_sum_assignment(-observed_matrix)]))
    minimum = max(1, int(math.ceil(0.250 * fs_hz)))
    eligible = np.asarray([shift for shift in range(1, len(envelopes)) if min(shift, len(envelopes) - shift) >= minimum])
    if not len(eligible):
        return math.nan
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(permutations):
        shift = int(rng.choice(eligible))
        matrix, _, _ = assignment_score_matrix(np.roll(envelopes, shift, axis=0), references, fs_hz)
        null.append(float(np.sum(matrix[linear_sum_assignment(-matrix)])))
    return float((1 + np.sum(np.asarray(null) >= observed)) / (permutations + 1))


def _align_stability(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    aligned, _, _ = align_components(reference, candidate)
    count = reference.shape[1]
    return np.abs(np.diag(np.corrcoef(standardize_components(reference).T, aligned.T)[:count, count:]))


def leave_one_view_out(
    views: Sequence[np.ndarray], reference: np.ndarray, separator: str, fs_hz: float, runs: int
) -> dict[str, Any]:
    values = []
    for omitted in range(len(views)):
        subset = [view for index, view in enumerate(views) if index != omitted]
        if separator == "iva_l_sos":
            result = separate_iva_views(subset, iva_runs=runs, seed=DEFAULT_SEED + omitted,
                                        variant=separator, n_components=reference.shape[1])
        else:
            result = separate_ntf_views(subset, fs_hz, reference.shape[1], runs, DEFAULT_SEED + omitted)
        values.append(_align_stability(reference, result.components))
    correlations = np.asarray(values)
    per_omission = np.median(correlations, axis=1)
    return {"median_correlation": float(np.median(correlations)),
            "accepted_omissions": int(np.sum(per_omission >= 0.75)), "required_omissions": 7,
            "per_omission": correlations.tolist()}


def _component_dependence(components: np.ndarray, fs_hz: float) -> tuple[float, float]:
    correlation = np.corrcoef(components, rowvar=False)
    off_diagonal = np.abs(correlation[np.triu_indices(components.shape[1], 1)])
    return float(np.mean(off_diagonal)), float(lagged_dependence(components, lag_samples(fs_hz, (25, 50, 100, 200, 400))))


def _plot_temporal(path: Path, times: np.ndarray, references: np.ndarray, labels: Sequence[str], signals: dict[str, np.ndarray]) -> None:
    import matplotlib.pyplot as plt

    experiments = [spec.experiment_id for spec in movement_experiment_matrix()]
    fig, axes = plt.subplots(len(experiments), 1, figsize=(12, 2.2 * len(experiments)), sharex=True)
    for axis, experiment in zip(axes, experiments):
        for index in range(references.shape[1]):
            axis.plot(times, references[:, index] + index * 1.3, linewidth=2, alpha=0.7, label=f"video {labels[index]}")
        columns = [key for key in signals if key.startswith(f"{experiment}_envelope_")]
        for index, key in enumerate(columns):
            axis.plot(times, signals[key] + index * 1.3, linewidth=0.8, label=f"CSI c{index + 1}")
        axis.set_title(experiment)
        axis.grid(alpha=0.2)
        axis.legend(ncol=5, fontsize=7, loc="upper right")
    axes[-1].set_xlabel("seconds from recording start")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _separate(spec: MovementExperiment, views: Sequence[np.ndarray], dataset: ComplexDataset, runs: int) -> SeparationResult:
    if spec.separator == "sobi":
        return separate_sobi_views(views, dataset.fs_hz, spec.n_components)
    if spec.separator == "fastica":
        return separate_fastica_views(views, seed=DEFAULT_SEED, n_components=spec.n_components)
    if spec.separator in {"iva_g", "iva_l_sos"}:
        return separate_iva_views(views, iva_runs=runs, seed=DEFAULT_SEED, variant=spec.separator,
                                  n_components=spec.n_components)
    return separate_ntf_views(views, dataset.fs_hz, spec.n_components, runs, DEFAULT_SEED)


def _run_recording(
    dataset: ComplexDataset, timeline: pd.DataFrame, video_path: Path, roi_config: Path,
    output_dir: Path, runs: int, permutations: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    times = np.arange(len(dataset.csi), dtype=float) / dataset.fs_hz
    video = extract_video_motion_reference(video_path, roi_config, dataset.label, times, output_dir)
    moving = [index for index, activity in enumerate(video.activities) if activity != "stationary"]
    if len(moving) != 2:
        raise ValueError(f"{dataset.label} must define exactly two moving and one stationary-control ROI")
    references = video.csi_energy[:, moving]
    slots = [video.person_slots[index] for index in moving]
    activities = [video.activities[index] for index in moving]
    prepared: dict[str, list[np.ndarray]] = {}
    summaries: list[dict[str, Any]] = []
    assignments: list[dict[str, Any]] = []
    matrices: list[dict[str, Any]] = []
    stability: dict[str, Any] = {}
    signals: dict[str, np.ndarray] = {"time_s": times}
    raw_arrays: dict[str, np.ndarray] = {"time_s": times, "video_references": references}
    for spec in movement_experiment_matrix():
        if spec.representation not in prepared:
            prepared[spec.representation], _ = _prepare_views(dataset, spec.representation, True)
        views = prepared[spec.representation]
        separated = _separate(spec, views, dataset, runs)
        assigned, matrix_rows, envelopes = assign_movements(
            separated.components, references, slots, activities, dataset.fs_hz, timeline,
            DEFAULT_SEED + sum(ord(char) for char in spec.experiment_id),
        )
        pvalue = circular_shift_assignment_pvalue(envelopes, references, dataset.fs_hz, permutations,
                                                   DEFAULT_SEED + sum(ord(char) for char in spec.experiment_id))
        component_correlation, dependence = _component_dependence(separated.components, dataset.fs_hz)
        if spec.experiment_id in {"M3", "M5"}:
            stability[spec.experiment_id] = leave_one_view_out(
                views, separated.components, spec.separator, dataset.fs_hz, runs
            )
        for row in assigned:
            assignments.append({"recording": dataset.label, "experiment_id": spec.experiment_id, **row})
        for row in matrix_rows:
            matrices.append({"recording": dataset.label, "experiment_id": spec.experiment_id, **row})
        for component in range(spec.n_components):
            signals[f"{spec.experiment_id}_component_{component + 1}"] = separated.components[:, component]
            signals[f"{spec.experiment_id}_envelope_{component + 1}"] = envelopes[:, component]
        raw_arrays[f"{spec.experiment_id}_components"] = separated.components
        raw_arrays[f"{spec.experiment_id}_view_components"] = separated.view_components
        summaries.append({
            "recording": dataset.label, "experiment_id": spec.experiment_id,
            "representation": spec.representation, "separator": spec.separator,
            "components": spec.n_components, "role": spec.role,
            "median_assignment_score": float(np.median([row["assignment_score"] for row in assigned])),
            "median_assigned_spearman": float(np.median([row["spearman_correlation"] for row in assigned])),
            "median_assignment_margin": float(np.median([row["assignment_margin"] for row in assigned])),
            "component_abs_correlation": component_correlation, "lagged_dependence": dependence,
            "seed_consensus_correlation": separated.convergence.get("seed_consensus_correlation", 1.0),
            "cross_view_stability": separated.median_view_correlation,
            "circular_shift_p_value": pvalue, "converged": separated.convergence.get("converged", True),
            "reconstruction_error": separated.reconstruction_error,
        })
    pd.DataFrame(signals).to_csv(output_dir / "components_and_envelopes.csv", index=False)
    write_csv(output_dir / "assignment_matrices.csv", matrices)
    write_csv(output_dir / "movement_assignments.csv", assignments)
    write_csv(output_dir / "experiment_summary.csv", summaries)
    np.savez_compressed(output_dir / "raw_movement_arrays.npz", **raw_arrays)
    diagnostics = [
        {"experiment_id": key, "omitted_view": index, "component": component,
         "correlation": value}
        for key, detail in stability.items()
        for index, row in enumerate(detail["per_omission"])
        for component, value in enumerate(row)
    ]
    write_csv(output_dir / "rank_stability_diagnostics.csv", diagnostics)
    (output_dir / "stability.json").write_text(json.dumps(stability, indent=2), encoding="utf-8")
    _plot_temporal(output_dir / "movement_temporal_overlay.png", times, references, activities, signals)
    return summaries, assignments, matrices, stability


def evaluate_movement_gate(
    summaries: Sequence[dict[str, Any]], assignments: Sequence[dict[str, Any]],
    stability: dict[str, dict[str, Any]], roles: dict[str, str],
) -> dict[str, Any]:
    same = [label for label, role in roles.items() if role in {"development", "replication"}]
    stress = next((label for label, role in roles.items() if role == "stress_test"), None)
    m3_same = [row for row in assignments if row["recording"] in same and row["experiment_id"] == "M3"]
    b1_same = [row for row in assignments if row["recording"] in same and row["experiment_id"] == "B1"]
    m3_stress = [row for row in assignments if row["recording"] == stress and row["experiment_id"] == "M3"]
    m3_summary = [row for row in summaries if row["recording"] in same and row["experiment_id"] == "M3"]
    b1_summary = [row for row in summaries if row["recording"] in same and row["experiment_id"] == "B1"]
    pvalues = [float(row["circular_shift_p_value"]) for row in m3_summary]
    combined_p = float(combine_pvalues(pvalues, method="fisher").pvalue) if len(pvalues) == 2 else math.nan
    def median(rows: Sequence[dict[str, Any]], key: str, default: float = math.nan) -> float:
        return float(np.median([float(row[key]) for row in rows])) if rows else default
    conditions = {
        "distinct_components_both_same_activity_recordings": all(
            len({row["component_index"] for row in m3_same if row["recording"] == label}) == 2 for label in same
        ),
        "assigned_spearman_median_at_least_0_45": median(m3_same, "spearman_correlation", -math.inf) >= 0.45,
        "no_assigned_spearman_below_0_30": bool(m3_same) and min(row["spearman_correlation"] for row in m3_same) >= 0.30,
        "assignment_margin_median_at_least_0_10": median(m3_same, "assignment_margin", -math.inf) >= 0.10,
        "seed_consensus_at_least_0_80": bool(m3_summary) and min(row["seed_consensus_correlation"] for row in m3_summary) >= 0.80,
        "leave_one_view_out_at_least_7_of_9": all(
            stability.get(label, {}).get("M3", {}).get("accepted_omissions", 0) >= 7 for label in same
        ),
        "stand_onset_error_at_most_0_20_s": bool([row for row in m3_same if row["activity"] == "stand_up"]) and max(
            row["stand_onset_error_s"] for row in m3_same if row["activity"] == "stand_up"
        ) <= 0.20,
        "combined_circular_shift_p_below_0_05": combined_p < 0.05,
        "median_score_exceeds_B1_by_0_05": median(m3_same, "assignment_score", -math.inf) >= median(b1_same, "assignment_score", math.inf) + 0.05,
        "lagged_dependence_not_25_percent_worse_than_B1": median(m3_summary, "lagged_dependence", math.inf) <= 1.25 * median(b1_summary, "lagged_dependence", -math.inf),
        "stress_correlations_at_least_0_35": len(m3_stress) == 2 and min(row["spearman_correlation"] for row in m3_stress) >= 0.35,
        "stress_margins_at_least_0_05": len(m3_stress) == 2 and min(row["assignment_margin"] for row in m3_stress) >= 0.05,
    }
    return {"pass": all(conditions.values()), "exploratory": True, "combined_circular_shift_p_value": combined_p,
            "conditions": conditions}


def _markdown_table(rows: Sequence[dict[str, Any]]) -> str:
    if not rows:
        return "No rows available."
    columns = list(rows[0])
    def cell(value: Any) -> str:
        if isinstance(value, float):
            return f"{value:.6f}" if math.isfinite(value) else "N/A"
        return str(value).replace("|", "\\|")
    return "\n".join(("| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |",
                      *("| " + " | ".join(cell(row.get(column, "")) for column in columns) + " |" for row in rows)))


def _render_report(summaries: Sequence[dict[str, Any]], assignments: Sequence[dict[str, Any]], gate: dict[str, Any]) -> str:
    return f"""# Software-only movement separation enhancement

## Exploratory result

M3 movement-recovery gate: **{'PASS' if gate['pass'] else 'FAIL'}**.

All available recordings were examined while developing this study. Results are exploratory and are not independent generalization evidence. Video-derived traces were used only after label-blind CSI separation and quality selection.

## Frozen experiment matrix

{_markdown_table([asdict(spec) for spec in movement_experiment_matrix()])}

## Separation and stability summary

{_markdown_table(summaries)}

## Video-motion assignments

{_markdown_table(assignments)}

## M3 acceptance gate

Combined same-activity circular-shift p-value: {gate['combined_circular_shift_p_value']:.6f}.

{_markdown_table([{'condition': key, 'passed': value} for key, value in gate['conditions'].items()])}

## Interpretation constraints

- The stationary participant is a negative-control ROI and is not assigned as a source.
- The supported claim is limited to two reproducible movement-related components in these clips.
- CSI inputs, source videos, `data/`, and `main.ipynb` were not modified.
"""


def _render_pdf(path: Path, report: str) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    fixed = datetime(2000, 1, 1, tzinfo=timezone.utc)
    with PdfPages(path, metadata={"Title": "Movement enhancement", "CreationDate": fixed, "ModDate": fixed}) as pdf:
        lines = report.splitlines()
        for start in range(0, len(lines), 46):
            figure = plt.figure(figsize=(8.27, 11.69))
            figure.text(0.04, 0.97, "\n".join(lines[start:start + 46]), va="top", family="monospace", fontsize=6.5)
            pdf.savefig(figure)
            plt.close(figure)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_movement_enhancement(
    recordings: Sequence[tuple[str, Path, str]], output_dir: Path, repo_root: Path,
    roi_config: Path, runs: int = 20, permutations: int = 199,
) -> dict[str, Path]:
    """Run the frozen three-recording movement enhancement study."""
    if runs <= 0 or permutations <= 0:
        raise ValueError("runs and permutations must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    all_summaries: list[dict[str, Any]] = []
    all_assignments: list[dict[str, Any]] = []
    all_matrices: list[dict[str, Any]] = []
    all_stability: dict[str, dict[str, Any]] = {}
    roles: dict[str, str] = {}
    for label, timeline_path, role in recordings:
        roles[label] = role
        dataset = load_complex_dataset(repo_root / "data", label)
        timeline = load_timeline(timeline_path, label, dataset.duration_s)
        videos = sorted((repo_root / "data").glob(f"**/{label}.mp4"))
        if len(videos) != 1:
            raise FileNotFoundError(f"Expected exactly one video for {label}; found {len(videos)}")
        summaries, assignments, matrices, stability = _run_recording(
            dataset, timeline, videos[0], roi_config, output_dir / label, runs, permutations
        )
        for row in summaries:
            row["recording_role"] = role
        all_summaries.extend(summaries)
        all_assignments.extend(assignments)
        all_matrices.extend(matrices)
        all_stability[label] = stability
    write_csv(output_dir / "movement_summary.csv", all_summaries)
    write_csv(output_dir / "movement_assignments.csv", all_assignments)
    write_csv(output_dir / "assignment_matrices.csv", all_matrices)
    gate = evaluate_movement_gate(all_summaries, all_assignments, all_stability, roles)
    report_path = output_dir / "movement_enhancement_report.md"
    pdf_path = output_dir / "movement_enhancement_report.pdf"
    report = _render_report(all_summaries, all_assignments, gate)
    report_path.write_text(report, encoding="utf-8")
    _render_pdf(pdf_path, report)
    manifest_path = output_dir / "movement_enhancement_manifest.json"
    paths = {"summary": output_dir / "movement_summary.csv", "assignments": output_dir / "movement_assignments.csv",
             "matrices": output_dir / "assignment_matrices.csv", "report": report_path, "pdf_report": pdf_path,
             "manifest": manifest_path, **{f"{label}_outputs": output_dir / label for label, _, _ in recordings}}
    manifest = {
        "study": "software-only movement separation enhancement", "exploratory": True,
        "python": platform.python_version(), "recordings": [
            {"label": label, "timeline": str(path), "role": role} for label, path, role in recordings
        ],
        "roi_config": str(roi_config), "roi_config_sha256": _sha256(roi_config),
        "experiment_matrix": [asdict(spec) for spec in movement_experiment_matrix()],
        "fixed_parameters": {"video_fps": VIDEO_FPS, "video_difference_threshold": 8.0,
                             "video_smoothing_ms": 100, "motion_bands_hz": MOTION_BANDS,
                             "assignment_formula": "0.70*zero_lag_spearman+0.30*spectral_cosine_0.5_10_hz",
                             "runs": runs, "permutations": permutations, "excluded_shift_ms": 250,
                             "random_seed": DEFAULT_SEED},
        "label_use": "Video motion and timelines are evaluation-only; CSI selection and separation are label-blind.",
        "gate": gate, "outputs": {name: str(path) for name, path in paths.items()},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return paths
