from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import wimans_pipeline.evaluation_integrity as integrity
from wimans_pipeline.evaluation_integrity import (
    CorrectedMotionReference,
    KEYFRAME_INDICES,
    VideoROIKeyframe,
    admissible_circular_shifts,
    circular_moving_block_bootstrap_ci,
    circular_shift_assignment_pvalue,
    evaluate_reference_integrity,
    extract_corrected_motion_reference,
    interpolate_roi_keyframes,
    load_frozen_components,
    load_roi_keyframes,
    parse_ffmpeg_showinfo_pts,
    score_timing_sensitivity,
)
from wimans_pipeline.movement_enhancement import movement_experiment_matrix, separate_ntf_views


def keyframes(recording: str = "clip") -> list[VideoROIKeyframe]:
    rows = []
    definitions = (
        (1, "walk", (0.02, 0.10, 0.30, 0.90), (0.20, 0.10, 0.48, 0.90)),
        (2, "stationary", (0.68, 0.10, 0.98, 0.90), (0.68, 0.10, 0.98, 0.90)),
        (3, "rotation", (0.40, 0.10, 0.60, 0.90), (0.40, 0.10, 0.60, 0.90)),
    )
    for slot, activity, start, end in definitions:
        for frame_index in KEYFRAME_INDICES:
            alpha = frame_index / 89
            box = tuple((1 - alpha) * left + alpha * right for left, right in zip(start, end))
            rows.append(VideoROIKeyframe(recording, slot, activity, frame_index, *box, "test"))
    return rows


def make_reference(overlap: bool = False) -> CorrectedMotionReference:
    frames = np.arange(90)
    times = frames / 30.0
    first = 0.2 + np.sin(2 * np.pi * 1.0 * times) ** 2
    second = 0.2 + np.sin(2 * np.pi * 4.0 * times + 0.7) ** 2
    stationary = np.full(90, 0.05)
    normalized = np.column_stack((first / first.max(), stationary, second / second.max()))
    raw = np.column_stack((np.full(90, 5.0), np.ones(90), np.full(90, 4.0)))
    track = interpolate_roi_keyframes(keyframes())
    if overlap:
        mask = track.person_slot == 3
        track.loc[mask, ["x0", "y0", "x1", "y1"]] = track.loc[
            track.person_slot == 1, ["x0", "y0", "x1", "y1"]
        ].to_numpy()
    return CorrectedMotionReference(
        "clip", (1, 2, 3), ("walk", "stationary", "rotation"), times,
        raw, raw.copy(), normalized, times, normalized.copy(), track, 0.0, 5.0,
    )


def test_keyframe_loading_and_exact_linear_interpolation(tmp_path: Path) -> None:
    path = tmp_path / "rois.csv"
    pd.DataFrame([row.__dict__ for row in keyframes()]).to_csv(path, index=False)

    loaded = load_roi_keyframes(path, "clip")
    track = interpolate_roi_keyframes(loaded)
    slot = track.loc[track.person_slot == 1].set_index("frame_index")

    assert len(track) == 270
    assert slot.loc[15, "x0"] == pytest.approx(0.02 + (0.20 - 0.02) * 15 / 89)
    assert slot.loc[89, "x1"] == pytest.approx(0.48)
    assert set(track.frame_index) == set(range(90))


def test_keyframe_validation_rejects_missing_frame(tmp_path: Path) -> None:
    path = tmp_path / "rois.csv"
    frame = pd.DataFrame([row.__dict__ for row in keyframes()])
    frame = frame.loc[~((frame.person_slot == 1) & (frame.frame_index == 15))]
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match="keyframes must be exactly"):
        load_roi_keyframes(path)


def test_presentation_timestamp_parser_and_failures() -> None:
    stderr = "\n".join(
        f"[Parsed_showinfo_0] n: {index} pts: {index * 1001} pts_time:{value:.6f} pos: 0"
        for index, value in enumerate((2.0, 2.033367, 2.066733))
    )
    assert np.allclose(parse_ffmpeg_showinfo_pts(stderr), (0.0, 0.033367, 0.066733))
    with pytest.raises(ValueError, match="missing frame"):
        parse_ffmpeg_showinfo_pts(stderr.replace("n: 1", "n: 2"))
    with pytest.raises(ValueError, match="strictly increasing"):
        parse_ffmpeg_showinfo_pts(stderr.replace("2.066733", "2.030000"))


def test_extraction_tracks_moving_regions_and_uses_shared_scale(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    frames = []
    for index in range(90):
        frame = np.zeros((40, 100, 3), dtype=np.uint8)
        frame[8:18, 3 + index // 6:9 + index // 6] = 255
        frame[20:30, 43:50] = 255 if index % 2 else 0
        frame[8:18, 75:82] = 50
        frames.append(frame)
    monkeypatch.setattr(integrity.iio, "imiter", lambda *_args, **_kwargs: iter(frames))
    monkeypatch.setattr(integrity, "extract_frame_pts", lambda *_args, **_kwargs: np.arange(90) / 30)

    result = extract_corrected_motion_reference(tmp_path / "clip.mp4", keyframes(), "clip")

    assert np.median(result.smoothed_energy[:, 1]) < 0.1 * np.median(result.smoothed_energy[:, [0, 2]])
    assert np.median(result.normalized_energy[:, 1]) < 0.1 * np.median(result.normalized_energy[:, [0, 2]])
    assert result.normalization_low == pytest.approx(np.percentile(result.smoothed_energy, 1))
    assert result.normalization_high == pytest.approx(np.percentile(result.smoothed_energy, 99))


def test_reference_integrity_thresholds_and_overlap_detection() -> None:
    accepted = evaluate_reference_integrity(make_reference())
    overlapping = evaluate_reference_integrity(make_reference(overlap=True))

    assert accepted["pass"]
    assert accepted["conditions"]["moving_to_stationary_ratios_at_least_3"]
    assert not overlapping["pass"]
    assert not overlapping["conditions"]["median_roi_iou_at_most_0_10"]


def test_timing_sensitivity_scores_all_offsets_without_best_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference = make_reference()
    components = reference.normalized_energy[:, [2, 0]]
    timeline = pd.DataFrame({"activity": ["stand_up"], "start_s": [0.5]})
    monkeypatch.setattr(integrity, "corrected_motion_envelope", lambda values, _fs: values)

    scored = score_timing_sensitivity(
        "M5", components, reference, timeline, bootstrap_runs=9, permutations=7, seed=3,
    )

    assert {row["offset_frames"] for row in scored["assignments"]} == set(range(-3, 4))
    assert sum(row["official_zero_offset"] for row in scored["assignments"]) == 2
    assert "best_offset" not in scored
    assert len(scored["bootstrap"]) == 2


def test_circular_bootstrap_wraps_and_is_deterministic() -> None:
    left = np.arange(12, dtype=float)
    right = left[::-1]
    first = circular_moving_block_bootstrap_ci(left, right, fs_hz=100.0, replicates=31, seed=9)
    second = circular_moving_block_bootstrap_ci(left, right, fs_hz=100.0, replicates=31, seed=9)

    assert first == second
    assert np.isfinite(first).all()


def test_circular_shifts_exclude_250ms_and_are_unique() -> None:
    eligible = admissible_circular_shifts(100, fs_hz=20.0)
    envelopes = np.column_stack((np.sin(np.arange(100)), np.cos(np.arange(100))))
    references = envelopes.copy()
    first = circular_shift_assignment_pvalue(envelopes, references, 20.0, permutations=17, seed=4)
    second = circular_shift_assignment_pvalue(envelopes, references, 20.0, permutations=17, seed=4)

    assert eligible.min() == 5 and eligible.max() == 95
    assert first[0] == second[0]
    assert np.array_equal(first[2], second[2])
    assert len(np.unique(first[2])) == len(first[2]) == 17
    assert all(min(shift, 100 - shift) >= 5 for shift in first[2])


def test_ntf_cross_view_stability_is_not_fabricated_one() -> None:
    rng = np.random.default_rng(2)
    views = [rng.normal(size=(80, 3)) for _ in range(3)]
    result = separate_ntf_views(views, fs_hz=40.0, runs=2, max_iter=20)

    assert np.isnan(result.median_view_correlation)
    assert result.convergence["seed_consensus_interpretation"] == "temporal_factor_reproducibility"


def test_frozen_loading_hashes_shapes_and_never_needs_separator(tmp_path: Path) -> None:
    samples = 24
    arrays: dict[str, np.ndarray] = {"time_s": np.arange(samples) / 10}
    for spec in movement_experiment_matrix():
        arrays[f"{spec.experiment_id}_components"] = np.ones((samples, spec.n_components))
        arrays[f"{spec.experiment_id}_view_components"] = np.ones((samples, spec.n_components, 2))
    path = tmp_path / "raw_movement_arrays.npz"
    np.savez_compressed(path, **arrays)

    times, components, provenance = load_frozen_components(path)

    assert len(times) == samples
    assert set(components) == {spec.experiment_id for spec in movement_experiment_matrix()}
    assert all(len(row["array_sha256"]) == 64 for row in provenance)
    assert len({row["source_file_sha256"] for row in provenance}) == 1
