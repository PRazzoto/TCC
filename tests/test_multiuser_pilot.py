from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wimans_pipeline.multiuser_pilot import (
    Candidate,
    PilotConfig,
    align_components,
    assign_activities,
    build_candidate_views,
    circular_shift_pvalue,
    extract_consensus,
    lag_samples,
    load_timeline,
    medoid_index,
    motion_envelope,
    relative_reconstruction_error,
    separate_view,
    sobi,
    standardize_components,
    whiten_three,
)


def test_build_candidate_views_covers_all_pairs_and_strata() -> None:
    views = build_candidate_views(270)

    assert len(views) == 13
    assert sum(view.view_type == "txrx_pair" for view in views) == 9
    assert all(len(view.indices) == 30 for view in views if view.view_type == "txrx_pair")
    strata = [view for view in views if view.view_type == "stratified_subcarriers"]
    assert [len(view.indices) for view in strata] == [90, 90, 90]
    assert set().union(*(set(view.indices) for view in strata)) == set(range(270))


def test_lag_conversion_uses_physical_milliseconds() -> None:
    assert lag_samples(1000.0, (25, 50, 100, 200, 400)) == (25, 50, 100, 200, 400)
    assert lag_samples(10.0, (25, 50, 100)) == (1,)


def test_alignment_recovers_permutation_and_sign() -> None:
    t = np.linspace(0, 10, 1000)
    reference = np.column_stack([np.sin(t), np.cos(0.7 * t), np.sin(2.1 * t)])
    candidate = np.column_stack([-reference[:, 2], reference[:, 0], -reference[:, 1]])

    aligned, order, signs = align_components(reference, candidate)

    assert order.tolist() == [1, 2, 0]
    assert np.allclose(aligned, standardize_components(reference))
    assert signs.tolist() == [1.0, -1.0, -1.0]


def test_sobi_recovers_known_autocorrelated_sources() -> None:
    rng = np.random.default_rng(7)
    count = 5000
    sources = np.zeros((count, 3))
    coefficients = (0.2, 0.75, 0.97)
    for component, coefficient in enumerate(coefficients):
        noise = rng.normal(size=count)
        for index in range(1, count):
            sources[index, component] = coefficient * sources[index - 1, component] + noise[index]
    sources = standardize_components(sources)
    mixing = np.array([[1.0, 0.6, -0.2], [0.2, 1.0, 0.7], [0.8, -0.3, 1.0]])
    whitened, _ = whiten_three(sources @ mixing.T)

    recovered, _ = sobi(whitened, (1, 2, 5, 10, 20))
    aligned, _, _ = align_components(sources, recovered)
    correlations = np.diag(np.corrcoef(sources.T, aligned.T)[:3, 3:])

    assert np.median(correlations) > 0.85


def test_separation_reconstruction_is_finite_and_bounded() -> None:
    rng = np.random.default_rng(4)
    data = rng.normal(size=(800, 12))

    components, error, converged, _ = separate_view(data, "sobi", 0, (2, 5, 10))

    assert components.shape == (800, 3)
    assert converged
    assert math.isfinite(error)
    assert 0 <= error <= 1
    assert relative_reconstruction_error(data, data.copy()) == 0.0


def test_static_component_is_rejected_as_degenerate() -> None:
    dynamic = np.linspace(-1, 1, 100)
    values = np.column_stack([dynamic, dynamic**2, np.ones(100)])

    try:
        standardize_components(values)
    except ValueError as exc:
        assert "degenerate" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("a static source must not be accepted as a candidate component")


def test_consensus_uses_medoid_and_requires_multiple_txrx_views() -> None:
    rng = np.random.default_rng(3)
    t = np.linspace(0, 20, 1200)
    base = standardize_components(
        np.column_stack([np.sin(t), np.cos(0.63 * t), np.sign(np.sin(0.21 * t))])
    )
    candidates = []
    for view in range(3):
        noise = 0.01 * view * rng.normal(size=base.shape)
        candidates.append(
            Candidate(
                candidate_id=f"sobi__txrx_{view + 1}__seed_00",
                method="sobi",
                view_name=f"txrx_{view + 1}",
                view_type="txrx_pair",
                txrx_pair=f"txrx_{view + 1}",
                seed=0,
                components=base + noise,
                reconstruction_error=0.1,
                converged=True,
            )
        )

    groups, _ = extract_consensus(candidates, "sobi", corr_threshold=0.8, min_txrx_views=2)

    assert len(groups) == 3
    assert all(group.txrx_views == 3 for group in groups)
    assert all(group.median_abs_correlation > 0.99 for group in groups)
    assert all("txrx_1" in group.medoid_id for group in groups)

    unstable = [candidates[0]]
    rejected, _ = extract_consensus(unstable, "sobi", corr_threshold=0.8, min_txrx_views=2)
    assert rejected == []


def test_medoid_selection_prefers_central_candidate() -> None:
    similarity = np.array([[1.0, 0.9, 0.6], [0.9, 1.0, 0.8], [0.6, 0.8, 1.0]])
    assert medoid_index(similarity) == 1


def test_hungarian_activity_assignment_is_automatic() -> None:
    rows = [
        {"component_index": 0, "stand_up_score": 0.9, "walk_score": 0.2},
        {"component_index": 1, "stand_up_score": 0.3, "walk_score": 0.8},
        {"component_index": 2, "stand_up_score": 0.1, "walk_score": 0.1},
    ]

    assignments, matrix, score = assign_activities(rows)

    assert matrix.shape == (3, 2)
    assert {(row["component_index"], row["activity"]) for row in assignments} == {
        (0, "stand_up"),
        (1, "walk"),
    }
    assert score == pytest.approx(1.7)


def test_motion_envelope_and_shift_test_are_deterministic(tmp_path: Path) -> None:
    fs = 100.0
    times = np.arange(300) / fs
    stand = np.exp(-((times - 0.8) / 0.08) ** 2)
    walk = ((times > 1.0) & (times < 2.6)) * np.sin(2 * np.pi * 2 * times)
    timeline_path = tmp_path / "timeline.csv"
    pd.DataFrame(
        [
            ["x", 1, "a", "stationary", 0.0, 0.5, 1.0, ""],
            ["x", 1, "a", "stand_up", 0.5, 1.0, 1.0, ""],
            ["x", 1, "a", "stationary", 1.0, 3.0, 1.0, ""],
            ["x", 2, "b", "stationary", 0.0, 3.0, 1.0, ""],
            ["x", 3, "c", "stationary", 0.0, 1.0, 1.0, ""],
            ["x", 3, "c", "walk", 1.0, 2.6, 1.0, ""],
            ["x", 3, "c", "stationary", 2.6, 3.0, 1.0, ""],
        ],
        columns=("recording", "person_slot", "location", "activity", "start_s", "end_s", "confidence", "notes"),
    ).to_csv(timeline_path, index=False)
    timeline = load_timeline(timeline_path, "x", 3.0)
    envelopes = [motion_envelope(stand, fs), motion_envelope(walk, fs)]
    metric_rows = []
    from wimans_pipeline.multiuser_pilot import component_activity_metrics

    for index, envelope in enumerate(envelopes):
        row = component_activity_metrics(envelope, times, timeline, fs)
        row["component_index"] = index
        metric_rows.append(row)
    _, _, observed = assign_activities(metric_rows)
    first = circular_shift_pvalue(envelopes, times, timeline, fs, observed, 39, seed=8)
    second = circular_shift_pvalue(envelopes, times, timeline, fs, observed, 39, seed=8)

    assert 0 < first <= 1
    assert first == second
