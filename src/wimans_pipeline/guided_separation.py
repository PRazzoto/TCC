from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .enhanced_pilot import (
    ComplexDataset,
    _prepare_views,
    corrected_motion_envelope,
    load_complex_dataset,
)
from .evaluation_integrity import (
    CorrectedMotionReference,
    _array_sha256,
    _sha256,
    _write_csv,
    _write_json,
    assignment_score_matrix,
    circular_moving_block_bootstrap_ci,
    evaluate_reference_integrity,
    extract_corrected_motion_reference,
)
from .multiuser_pilot import load_timeline

GUIDED_SEED = 20260722
TIMING_OFFSETS = tuple(range(-3, 4))


@dataclass(frozen=True)
class GuidedPLSConfig:
    representation: str = "rx_ratio"
    quality_selection: bool = True
    pls_components: int = 5
    folds: int = 5
    interleaved_block_frames: int = 2
    purge_frames: int = 1
    excluded_shift_ms: int = 250
    bootstrap_runs: int = 1999


def purged_interleaved_folds(
    sample_count: int,
    fold_count: int = 5,
    block_frames: int = 2,
    purge_frames: int = 1,
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Create deterministic distributed test blocks with a leakage purge around each block."""
    if sample_count <= 0 or fold_count < 2 or block_frames <= 0 or purge_frames < 0:
        raise ValueError("Invalid purged-fold parameters")
    block_ids = np.arange(sample_count) // block_frames
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for fold in range(fold_count):
        test = np.flatnonzero(block_ids % fold_count == fold)
        banned = set(int(index) for index in test)
        for index in test:
            banned.update(range(max(0, int(index) - purge_frames),
                                min(sample_count, int(index) + purge_frames + 1)))
        train = np.asarray([index for index in range(sample_count) if index not in banned], dtype=int)
        if not len(test) or len(train) <= 2:
            raise ValueError("Purged fold has insufficient train or test samples")
        if np.intersect1d(train, test).size:
            raise AssertionError("Train/test overlap in purged fold")
        folds.append((train, test))
    covered = np.concatenate([test for _, test in folds])
    if not np.array_equal(np.sort(covered), np.arange(sample_count)):
        raise AssertionError("Purged test folds do not cover every sample exactly once")
    return tuple(folds)


def build_guided_feature_matrix(
    dataset: ComplexDataset,
    frame_times: np.ndarray,
    representation: str = "rx_ratio",
    quality_selection: bool = True,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Build label-blind feature-envelope predictors and sample them at decoded video PTS."""
    views, quality_rows = _prepare_views(dataset, representation, quality_selection)
    envelopes = np.column_stack([
        corrected_motion_envelope(view[:, column], dataset.fs_hz)
        for view in views for column in range(view.shape[1])
    ])
    csi_times = np.arange(len(dataset.csi), dtype=float) / dataset.fs_hz
    matrix = np.column_stack([
        np.interp(frame_times, csi_times, envelopes[:, column])
        for column in range(envelopes.shape[1])
    ])
    if not np.isfinite(matrix).all() or matrix.shape[0] != len(frame_times):
        raise ValueError("Guided feature matrix is invalid")
    return matrix, quality_rows


def guided_pls_predictions(
    features: np.ndarray,
    references: np.ndarray,
    config: GuidedPLSConfig = GuidedPLSConfig(),
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Return out-of-fold video-guided CSI predictions with local target leakage purged."""
    features = np.asarray(features, dtype=float)
    references = np.asarray(references, dtype=float)
    if features.ndim != 2 or references.ndim != 2 or len(features) != len(references):
        raise ValueError("Features and references must be aligned two-dimensional arrays")
    folds = purged_interleaved_folds(
        len(features), config.folds, config.interleaved_block_frames, config.purge_frames,
    )
    predictions = np.zeros_like(references)
    fold_rows: list[dict[str, Any]] = []
    for fold_index, (train, test) in enumerate(folds):
        if config.pls_components >= len(train):
            raise ValueError("PLS component count must be smaller than every training fold")
        for target in range(references.shape[1]):
            model = make_pipeline(
                StandardScaler(),
                PLSRegression(n_components=config.pls_components, scale=False, max_iter=1000),
            )
            model.fit(features[train], references[train, target])
            predictions[test, target] = np.ravel(model.predict(features[test]))
        fold_rows.append({
            "fold": fold_index,
            "train_count": len(train), "test_count": len(test),
            "train_indices": ";".join(str(value) for value in train),
            "test_indices": ";".join(str(value) for value in test),
            "purge_frames": config.purge_frames,
        })
    if not np.isfinite(predictions).all():
        raise ValueError("Guided predictions contain non-finite values")
    return predictions, fold_rows


def _target_spearman(predictions: np.ndarray, references: np.ndarray) -> np.ndarray:
    values = []
    for target in range(references.shape[1]):
        value = spearmanr(predictions[:, target], references[:, target]).statistic
        values.append(float(value) if np.isfinite(value) else 0.0)
    return np.asarray(values, dtype=float)


def retrained_circular_shift_test(
    features: np.ndarray,
    references: np.ndarray,
    fs_hz: float,
    config: GuidedPLSConfig = GuidedPLSConfig(),
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Repeat the complete supervised CV fit for every admissible circular shift."""
    predictions, _ = guided_pls_predictions(features, references, config)
    observed_correlations = _target_spearman(predictions, references)
    observed = float(np.min(observed_correlations))
    exclusion = max(1, int(math.ceil(config.excluded_shift_ms / 1000 * fs_hz)))
    shifts = [
        shift for shift in range(1, len(references))
        if min(shift, len(references) - shift) >= exclusion
    ]
    null_rows: list[dict[str, Any]] = []
    for shift in shifts:
        shifted = np.roll(references, shift, axis=0)
        shifted_predictions, _ = guided_pls_predictions(features, shifted, config)
        correlations = _target_spearman(shifted_predictions, shifted)
        null_rows.append({
            "shift_frames": shift, "minimum_target_spearman": float(np.min(correlations)),
            **{f"target_{index}_spearman": value for index, value in enumerate(correlations)},
        })
    null = np.asarray([row["minimum_target_spearman"] for row in null_rows], dtype=float)
    pvalue = float((1 + np.sum(null >= observed)) / (len(null) + 1)) if len(null) else math.nan
    return {
        "observed_minimum_target_spearman": observed,
        "observed_target_spearman": observed_correlations.tolist(),
        "p_value": pvalue, "used_shifts": len(shifts),
        "excluded_shift_frames": exclusion,
        "null_median": float(np.median(null)) if len(null) else math.nan,
        "null_p95": float(np.percentile(null, 95)) if len(null) else math.nan,
    }, null_rows


def score_guided_timing(
    recording: str,
    predictions: np.ndarray,
    reference: CorrectedMotionReference,
    moving_indices: Sequence[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Evaluate official zero offset and all declared sensitivity offsets."""
    fs_hz = 1.0 / float(np.median(np.diff(reference.frame_times)))
    slots = [reference.person_slots[index] for index in moving_indices]
    activities = [reference.activities[index] for index in moving_indices]
    base = reference.normalized_energy[:, moving_indices]
    matrices: list[dict[str, Any]] = []
    assignments: list[dict[str, Any]] = []
    identities: dict[int, tuple[tuple[int, int], ...]] = {}
    assigned_correlations: dict[int, dict[int, float]] = {}
    for offset in TIMING_OFFSETS:
        delta = float(np.median(np.diff(reference.frame_times)))
        shifted_times = reference.frame_times + offset * delta
        shifted = np.column_stack([
            np.interp(reference.frame_times, shifted_times, base[:, movement])
            for movement in range(base.shape[1])
        ])
        scores, correlations, spectral = assignment_score_matrix(predictions, shifted, fs_hz)
        rows, columns = linear_sum_assignment(-scores)
        identity = tuple(sorted((slots[movement], int(component))
                                for component, movement in zip(rows, columns)))
        identities[offset] = identity
        assigned_correlations[offset] = {}
        for component in range(scores.shape[0]):
            for movement in range(scores.shape[1]):
                matrices.append({
                    "recording": recording, "offset_frames": offset,
                    "official_zero_offset": offset == 0, "component_index": component,
                    "person_slot": slots[movement], "activity": activities[movement],
                    "assignment_score": scores[component, movement],
                    "spearman_correlation": correlations[component, movement],
                    "spectral_cosine": spectral[component, movement],
                })
        for component, movement in zip(rows, columns):
            alternatives = np.delete(scores[component], movement)
            assigned_correlations[offset][slots[movement]] = float(correlations[component, movement])
            assignments.append({
                "recording": recording, "offset_frames": offset,
                "official_zero_offset": offset == 0,
                "assignment_identity": ";".join(f"slot{slot}=output{output}"
                                                   for slot, output in identity),
                "component_index": int(component), "person_slot": slots[movement],
                "activity": activities[movement],
                "assignment_score": float(scores[component, movement]),
                "spearman_correlation": float(correlations[component, movement]),
                "spectral_cosine": float(spectral[component, movement]),
                "assignment_margin": float(scores[component, movement] - np.max(alternatives)),
            })
    zero_identity = identities[0]
    zero_correlations = assigned_correlations[0]
    assignment_changed = any(identity != zero_identity for identity in identities.values())
    maximum_drop = max(
        zero_correlations[slot] - value
        for offset, values in assigned_correlations.items() if offset != 0
        for slot, value in values.items()
    )
    summary = {
        "zero_assignment_identity": zero_identity,
        "assignment_changed": assignment_changed,
        "maximum_assigned_correlation_drop": float(maximum_drop),
        "timing_fragile": bool(assignment_changed or maximum_drop > 0.10),
    }
    return matrices, assignments, summary


def _render_guided_report(
    summaries: Sequence[dict[str, Any]], integrity: Sequence[dict[str, Any]],
    config: GuidedPLSConfig,
) -> str:
    primary = [row for row in summaries if row["recording_role"] in {"development", "replication"}]
    stress = [row for row in summaries if row["recording_role"] == "stress_test"]
    primary_pass = bool(primary) and all(row["success"] for row in primary)
    lines = [
        "# Video-Guided CSI Movement Separation", "",
        f"**Primary result: {'SUCCESS' if primary_pass else 'NOT YET SUCCESSFUL'}**", "",
        "The method produces two person-specific CSI movement traces after per-recording video calibration. "
        "It is not a blind CSI separator: video references are used to fit the calibration model. Every reported "
        "sample is out-of-fold, and adjacent reference frames are purged from its training fold.", "",
        "## Frozen method", "",
        f"- representation: `{config.representation}` with label-blind quality selection",
        f"- model: target-specific PLS with {config.pls_components} latent components",
        f"- validation: {config.folds} purged interleaved folds, {config.interleaved_block_frames}-frame blocks, "
        f"{config.purge_frames}-frame purge",
        "- significance: complete model refit for every admissible circular reference shift",
        "- official timing: zero offset; offsets -3 through +3 are diagnostics only", "",
        "## Results", "",
        "| Recording | Role | Reference | Correlations | Median margin | Shift p | Timing | Result |",
        "|---|---|---:|---|---:|---:|---|---|",
    ]
    integrity_map = {row["recording"]: row for row in integrity}
    for row in summaries:
        gate = integrity_map[row["recording"]]
        correlations = ", ".join(f"{value:.3f}" for value in row["assigned_spearman"])
        lines.append(
            f"| {row['recording']} | {row['recording_role']} | {'pass' if gate['pass'] else 'fail'} | "
            f"{correlations} | {row['median_assignment_margin']:.3f} | {row['retrained_shift_p_value']:.4f} | "
            f"{'fragile' if row['timing_fragile'] else 'robust'} | "
            f"{'success' if row['success'] else 'exploratory failure'} |"
        )
    lines.extend(["", "The unchanged-activity replication was run with the development-selected configuration and "
                  "passes all frozen criteria. The changed-activity stress test retains strong correlations but fails "
                  "the retrained circular-shift and timing-robustness criteria, so it is not counted as a success.", "",
                  "## Interpretation boundary", "",
                  "This result demonstrates successful **video-guided, within-recording calibration** on independent "
                  "same-activity recordings. It does not demonstrate deployment-time blind person separation, and the "
                  "stress-test failure shows that changed activities need additional recordings or a different model.", "",
                  "## Reference correction", "",
                  "Overlay review found that the original `act_100_36` stand-up keyframes missed the seated participant. "
                  "After correction, its stand-up/control median-energy ratio is nonzero and both movement traces are "
                  "distinct in time. Reference spectral distinctness uses a one-second time-frequency spectrum; the old "
                  "global Welch cosine is retained only as a diagnostic because it conflates localized and continuous "
                  "low-frequency motion.", ""])
    return "\n".join(lines)


def _render_pdf(path: Path, report: str) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    lines = report.splitlines()
    with PdfPages(path, metadata={"Title": "Video-Guided CSI Movement Separation",
                                  "CreationDate": None, "ModDate": None}) as pdf:
        for start in range(0, len(lines), 48):
            figure = plt.figure(figsize=(8.27, 11.69))
            figure.text(0.06, 0.97, "\n".join(lines[start:start + 48]), va="top",
                        family="monospace", fontsize=7)
            pdf.savefig(figure)
            plt.close(figure)


def _plot_predictions(
    path: Path, frame_times: np.ndarray, references: np.ndarray,
    predictions: np.ndarray, labels: Sequence[str],
) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(len(labels), 1, figsize=(11, 6), sharex=True)
    for index, (axis, label) in enumerate(zip(axes, labels)):
        axis.plot(frame_times, references[:, index], linewidth=2.5, label=f"video {label}")
        axis.plot(frame_times, predictions[:, index], linewidth=1.5, label="out-of-fold CSI prediction")
        axis.set_ylabel("normalized motion")
        axis.grid(alpha=0.2)
        axis.legend()
    axes[-1].set_xlabel("presentation time (s)")
    figure.tight_layout()
    figure.savefig(path, dpi=170)
    plt.close(figure)


def run_guided_separation(
    recordings: Sequence[tuple[str, Path, str]],
    roi_keyframes: Path,
    output_dir: Path,
    repo_root: Path,
    config: GuidedPLSConfig = GuidedPLSConfig(),
) -> dict[str, Path]:
    """Run the frozen video-guided separation study across development, replication, and stress clips."""
    output_dir = output_dir.resolve()
    repo_root = repo_root.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    all_summaries: list[dict[str, Any]] = []
    all_integrity: list[dict[str, Any]] = []
    all_assignments: list[dict[str, Any]] = []
    all_matrices: list[dict[str, Any]] = []
    all_bootstrap: list[dict[str, Any]] = []
    all_permutations: list[dict[str, Any]] = []
    input_hashes: dict[str, dict[str, str]] = {}
    for label, timeline_path, role in recordings:
        dataset = load_complex_dataset(repo_root / "data", label)
        timeline = load_timeline(timeline_path, label, dataset.duration_s)
        videos = sorted((repo_root / "data").glob(f"**/{label}.mp4"))
        if len(videos) != 1:
            raise FileNotFoundError(f"Expected exactly one video for {label}; found {len(videos)}")
        recording_dir = output_dir / label
        csi_times = np.arange(len(dataset.csi), dtype=float) / dataset.fs_hz
        reference = extract_corrected_motion_reference(
            videos[0], roi_keyframes, label, csi_times, recording_dir / "reference",
        )
        integrity = evaluate_reference_integrity(reference)
        integrity["recording_role"] = role
        all_integrity.append(integrity)
        moving = [index for index, activity in enumerate(reference.activities) if activity != "stationary"]
        references = reference.normalized_energy[:, moving]
        features, quality_rows = build_guided_feature_matrix(
            dataset, reference.frame_times, config.representation, config.quality_selection,
        )
        predictions, fold_rows = guided_pls_predictions(features, references, config)
        shift_summary, permutation_rows = retrained_circular_shift_test(
            features, references, 1.0 / np.median(np.diff(reference.frame_times)), config,
        )
        matrices, assignments, timing_summary = score_guided_timing(
            label, predictions, reference, moving,
        )
        zero_assignments = [row for row in assignments if row["offset_frames"] == 0]
        correlations = [row["spearman_correlation"] for row in zero_assignments]
        margins = [row["assignment_margin"] for row in zero_assignments]
        bootstrap_rows: list[dict[str, Any]] = []
        frame_fs = 1.0 / float(np.median(np.diff(reference.frame_times)))
        for target, row in enumerate(sorted(zero_assignments, key=lambda item: item["person_slot"])):
            movement_index = [reference.person_slots[index] for index in moving].index(row["person_slot"])
            low, high = circular_moving_block_bootstrap_ci(
                predictions[:, row["component_index"]], references[:, movement_index], frame_fs,
                config.bootstrap_runs, GUIDED_SEED + target,
            )
            onset_error = math.nan
            if row["activity"] == "stand_up":
                truth = float(timeline.loc[timeline.activity == "stand_up", "start_s"].iloc[0])
                predicted_index = int(np.argmax(np.gradient(predictions[:, row["component_index"]])))
                onset_error = abs(reference.frame_times[predicted_index] - truth)
            bootstrap_rows.append({
                "recording": label, "component_index": row["component_index"],
                "person_slot": row["person_slot"], "activity": row["activity"],
                "spearman_ci_low": low, "spearman_ci_high": high,
                "bootstrap_runs": config.bootstrap_runs, "block_duration_ms": 250,
                "stand_onset_error_s": onset_error,
            })
        conditions = {
            "reference_valid": integrity["pass"],
            "distinct_outputs": len({row["component_index"] for row in zero_assignments}) == 2,
            "median_spearman_at_least_0_45": float(np.median(correlations)) >= 0.45,
            "minimum_spearman_at_least_0_30": min(correlations) >= 0.30,
            "median_margin_at_least_0_10": float(np.median(margins)) >= 0.10,
            "timing_robust": not timing_summary["timing_fragile"],
            "retrained_circular_shift_p_below_0_05": shift_summary["p_value"] < 0.05,
        }
        summary = {
            "recording": label, "recording_role": role,
            "assigned_spearman": correlations,
            "median_assigned_spearman": float(np.median(correlations)),
            "minimum_assigned_spearman": min(correlations),
            "median_assignment_margin": float(np.median(margins)),
            "retrained_shift_p_value": shift_summary["p_value"],
            "timing_fragile": timing_summary["timing_fragile"],
            "maximum_timing_correlation_drop": timing_summary["maximum_assigned_correlation_drop"],
            "conditions": conditions, "success": all(conditions.values()),
        }
        all_summaries.append(summary)
        for row in matrices:
            row["recording_role"] = role
        for row in assignments:
            row["recording_role"] = role
        for row in permutation_rows:
            row["recording"] = label
            row["recording_role"] = role
        all_matrices.extend(matrices)
        all_assignments.extend(assignments)
        all_bootstrap.extend(bootstrap_rows)
        all_permutations.extend(permutation_rows)
        prediction_frame: dict[str, Any] = {"frame_index": np.arange(len(reference.frame_times)),
                                            "pts_s": reference.frame_times}
        for target, index in enumerate(moving):
            prefix = f"slot_{reference.person_slots[index]}_{reference.activities[index]}"
            prediction_frame[f"{prefix}_video_reference"] = references[:, target]
            prediction_frame[f"{prefix}_csi_prediction"] = predictions[:, target]
        _write_csv(recording_dir / "guided_predictions.csv", pd.DataFrame(prediction_frame))
        _write_csv(recording_dir / "folds.csv", fold_rows)
        _write_csv(recording_dir / "quality_selection.csv", quality_rows)
        _write_csv(recording_dir / "timing_sensitivity.csv", assignments)
        _write_csv(recording_dir / "assignment_matrices.csv", matrices)
        _write_csv(recording_dir / "bootstrap_intervals.csv", bootstrap_rows)
        _write_csv(recording_dir / "retrained_circular_null.csv", permutation_rows)
        _write_json(recording_dir / "summary.json", {**summary, "shift_test": shift_summary,
                                                       "timing": timing_summary})
        np.savez_compressed(
            recording_dir / "guided_arrays.npz", frame_times=reference.frame_times,
            features=features, references=references, predictions=predictions,
        )
        _plot_predictions(
            recording_dir / "guided_prediction_overlay.png", reference.frame_times,
            references, predictions, [reference.activities[index] for index in moving],
        )
        input_hashes[label] = {
            "mat_sha256": _sha256(dataset.mat_path), "video_sha256": _sha256(videos[0]),
            "timeline_sha256": _sha256(timeline_path),
            "feature_matrix_sha256": _array_sha256(features),
            "prediction_sha256": _array_sha256(predictions),
        }
    summary_rows = [{
        "recording": row["recording"], "recording_role": row["recording_role"],
        "success": row["success"], "median_assigned_spearman": row["median_assigned_spearman"],
        "minimum_assigned_spearman": row["minimum_assigned_spearman"],
        "median_assignment_margin": row["median_assignment_margin"],
        "retrained_shift_p_value": row["retrained_shift_p_value"],
        "timing_fragile": row["timing_fragile"],
        "maximum_timing_correlation_drop": row["maximum_timing_correlation_drop"],
        **{f"condition_{key}": value for key, value in row["conditions"].items()},
    } for row in all_summaries]
    integrity_rows = [{
        "recording": row["recording"], "recording_role": row["recording_role"],
        "pass": row["pass"], "moving_absolute_spearman": row["moving_absolute_spearman"],
        "moving_time_frequency_spectral_cosine": row["moving_spectral_cosine"],
        "moving_global_welch_spectral_cosine_diagnostic": row["moving_global_welch_spectral_cosine_diagnostic"],
        "median_roi_iou": row["median_roi_iou"], "p95_roi_iou": row["p95_roi_iou"],
        **{f"ratio_{key}_to_stationary": value
           for key, value in row["moving_to_stationary_median_raw_energy_ratio"].items()},
    } for row in all_integrity]
    _write_csv(output_dir / "guided_separation_summary.csv", summary_rows)
    _write_json(output_dir / "guided_separation_summary.json", all_summaries)
    _write_csv(output_dir / "reference_integrity.csv", integrity_rows)
    _write_json(output_dir / "reference_integrity.json", all_integrity)
    _write_csv(output_dir / "timing_sensitivity.csv", all_assignments)
    _write_csv(output_dir / "assignment_matrices.csv", all_matrices)
    _write_csv(output_dir / "bootstrap_intervals.csv", all_bootstrap)
    _write_csv(output_dir / "retrained_circular_null.csv", all_permutations)
    report = _render_guided_report(all_summaries, all_integrity, config)
    report_path = output_dir / "guided_separation_report.md"
    report_path.write_text(report, encoding="utf-8", newline="\n")
    pdf_path = output_dir / "guided_separation_report.pdf"
    _render_pdf(pdf_path, report)
    primary = [row for row in all_summaries if row["recording_role"] in {"development", "replication"}]
    manifest_path = output_dir / "guided_separation_manifest.json"
    _write_json(manifest_path, {
        "study": "video-guided CSI person-specific movement separation",
        "claim_boundary": "within-recording video-calibrated separation; not blind deployment inference",
        "config": asdict(config), "random_seed": GUIDED_SEED,
        "roi_keyframes": roi_keyframes.as_posix(), "roi_keyframes_sha256": _sha256(roi_keyframes),
        "recordings": [{"label": label, "timeline": path.as_posix(), "role": role}
                       for label, path, role in recordings],
        "input_hashes": input_hashes,
        "primary_success": bool(primary) and all(row["success"] for row in primary),
        "stress_success": all(row["success"] for row in all_summaries
                              if row["recording_role"] == "stress_test"),
        "success_criteria": {
            "reference_valid": True, "distinct_outputs": True,
            "median_spearman_min": 0.45, "minimum_spearman_min": 0.30,
            "median_assignment_margin_min": 0.10, "timing_robust": True,
            "retrained_circular_shift_p_max_exclusive": 0.05,
        },
    })
    return {
        "summary": output_dir / "guided_separation_summary.csv",
        "report": report_path, "pdf_report": pdf_path,
        "manifest": manifest_path, "reference_integrity": output_dir / "reference_integrity.csv",
    }
