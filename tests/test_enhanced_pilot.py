from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from wimans_pipeline.enhanced_pilot import (
    ComplexDataset,
    FeatureView,
    activity_metrics,
    corrected_motion_envelope,
    experiment_matrix,
    extract_feature_views,
    load_complex_dataset,
    preprocess_feature_view,
    quality_select_view,
    reflected_sos_filter,
    separate_iva_views,
    valid_sample_mask,
)


def synthetic_csi(samples: int = 300, seed: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    amplitude = 1.0 + 0.1 * rng.normal(size=(samples, 3, 3, 30))
    phase = rng.uniform(-np.pi, np.pi, size=(samples, 3, 3, 30))
    return amplitude * np.exp(1j * phase)


def timeline(rows: list[list[object]]) -> pd.DataFrame:
    return pd.DataFrame(
        rows,
        columns=("recording", "person_slot", "location", "activity", "start_s", "end_s", "confidence", "notes"),
    )


def test_complex_loader_preserves_structured_csi() -> None:
    dataset = load_complex_dataset(Path("data"), "act_10_9")

    assert dataset.csi.shape == (2918, 3, 3, 30)
    assert np.iscomplexobj(dataset.csi)
    assert dataset.fs_hz > 900


def test_feature_families_have_fixed_nine_view_shapes() -> None:
    csi = synthetic_csi()

    amplitude = extract_feature_views(csi, "amplitude")
    amplitude_phase = extract_feature_views(csi, "amplitude_phase")
    rx_ratio = extract_feature_views(csi, "rx_ratio")

    assert len(amplitude) == len(amplitude_phase) == len(rx_ratio) == 9
    assert amplitude[0].data.shape == (300, 30)
    assert amplitude_phase[0].data.shape == (300, 88)
    assert rx_ratio[0].data.shape == (300, 90)
    assert len(np.unique(amplitude_phase[0].group_ids)) == 30


def test_phase_features_cancel_packet_wide_phase_offset() -> None:
    csi = synthetic_csi()
    offset = np.exp(1j * np.linspace(-5 * np.pi, 7 * np.pi, len(csi)))[:, None, None, None]

    first = extract_feature_views(csi, "amplitude_phase")
    shifted = extract_feature_views(csi * offset, "amplitude_phase")
    ratio_first = extract_feature_views(csi, "rx_ratio")
    ratio_shifted = extract_feature_views(csi * offset, "rx_ratio")

    assert np.allclose(first[0].data, shifted[0].data)
    assert np.allclose(ratio_first[0].data, ratio_shifted[0].data)


def test_quality_selection_is_deterministic_and_keeps_feature_groups() -> None:
    csi = synthetic_csi(samples=500)
    view = extract_feature_views(csi, "amplitude_phase")[0]

    selected_a, rows_a = quality_select_view(view, 200.0)
    selected_b, rows_b = quality_select_view(view, 200.0)

    assert selected_a.feature_names == selected_b.feature_names
    assert [row["selected"] for row in rows_a] == [row["selected"] for row in rows_b]
    assert sum(row["selected"] for row in rows_a) == 15
    assert len(np.unique(selected_a.group_ids)) == 15
    for group in np.unique(selected_a.group_ids):
        assert np.sum(selected_a.group_ids == group) == np.sum(view.group_ids == group)


def test_reflected_filter_and_envelope_remain_finite_at_boundaries() -> None:
    t = np.arange(600) / 200.0
    values = np.column_stack([np.sin(2 * np.pi * t), np.cos(3 * np.pi * t)])

    filtered = reflected_sos_filter(values, 200.0, None, 10.0)
    envelope = corrected_motion_envelope(values[:, 0], 200.0)
    mask = valid_sample_mask(t)

    assert filtered.shape == values.shape
    assert np.isfinite(filtered).all()
    assert np.isfinite(envelope).all()
    assert not mask[:20].any()
    assert not mask[-20:].any()


def test_global_stand_prediction_does_not_search_near_label() -> None:
    fs = 100.0
    times = np.arange(300) / fs
    envelope = np.exp(-((times - 2.0) / 0.08) ** 2)
    first_timeline = timeline([["x", 1, "a", "stand_up", 0.5, 1.0, 1.0, ""]])
    second_timeline = timeline([["x", 1, "a", "stand_up", 1.3, 1.8, 1.0, ""]])

    first = activity_metrics(envelope, times, first_timeline, fs, "stand_up")
    second = activity_metrics(envelope, times, second_timeline, fs, "stand_up")

    assert first["predicted_onset_s"] == second["predicted_onset_s"]
    assert first["onset_error_s"] != second["onset_error_s"]


def test_continuous_activity_reports_auc_as_unavailable() -> None:
    fs = 100.0
    times = np.arange(300) / fs
    envelope = np.sin(2 * np.pi * times) ** 2
    full = timeline([["x", 1, "a", "walk", 0.0, 3.0, 1.0, "censored"]])

    metrics = activity_metrics(envelope, times, full, fs, "walk")

    assert metrics["interval_coverage"] == 1.0
    assert math.isnan(metrics["roc_auc"])
    assert math.isnan(metrics["average_precision"])
    assert metrics["periodicity"] > 0


def test_preprocessing_preserves_samples_and_selected_columns() -> None:
    csi = synthetic_csi(samples=500)
    view = extract_feature_views(csi, "amplitude")[0]
    selected, _ = quality_select_view(view, 200.0)

    processed = preprocess_feature_view(selected, 200.0)

    assert processed.shape == selected.data.shape
    assert np.isfinite(processed).all()


def test_iva_recovers_synthetic_multiview_sources() -> None:
    rng = np.random.default_rng(12)
    samples, view_count = 2000, 5
    common = np.zeros((samples, 3))
    for source, coefficient in enumerate((0.2, 0.75, 0.95)):
        noise = rng.normal(size=samples)
        for index in range(1, samples):
            common[index, source] = coefficient * common[index - 1, source] + noise[index]
    common = (common - common.mean(axis=0)) / common.std(axis=0)
    views = []
    for _ in range(view_count):
        sources = common + 0.15 * rng.normal(size=common.shape)
        mixing = rng.normal(size=(3, 3))
        views.append(sources @ mixing.T)

    result = separate_iva_views(views, iva_runs=3, max_iter=128)
    correlation = np.abs(np.corrcoef(common.T, result.components.T)[:3, 3:])
    rows, columns = __import__("scipy.optimize", fromlist=["linear_sum_assignment"]).linear_sum_assignment(-correlation)

    assert result.components.shape == (samples, 3)
    assert np.median(correlation[rows, columns]) > 0.75
    assert result.view_components.shape == (samples, 3, view_count)


def test_experiment_matrix_predeclares_primary_configuration() -> None:
    specs = experiment_matrix()
    primary = [spec for spec in specs if spec.primary]

    assert [spec.experiment_id for spec in specs] == [
        "E0", "E1", "E2", "E3", "E4", "E5", "E6", "B_FASTICA"
    ]
    assert len(primary) == 1
    assert primary[0].experiment_id == "E5"
    assert primary[0].representation == "amplitude_phase"
    assert primary[0].separator == "iva_g"
