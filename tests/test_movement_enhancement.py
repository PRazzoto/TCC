from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linear_sum_assignment

import wimans_pipeline.movement_enhancement as movement
from wimans_pipeline import (
    extract_video_motion_reference as public_extract_video_motion_reference,
    run_movement_enhancement as public_run_movement_enhancement,
    separate_iva_views as public_separate_iva_views,
    separate_ntf_views as public_separate_ntf_views,
)
from wimans_pipeline.enhanced_pilot import extract_feature_views, separate_iva_views
from wimans_pipeline.movement_enhancement import (
    VideoROI,
    _cp_mu,
    assignment_score_matrix,
    circular_shift_assignment_pvalue,
    extract_video_motion_reference,
    reproducible_medoid_index,
    separate_ntf_views,
)


def synthetic_csi(samples: int = 400, seed: int = 9) -> np.ndarray:
    rng = np.random.default_rng(seed)
    amplitude = np.exp(0.1 * rng.normal(size=(samples, 3, 3, 30)))
    phase = rng.uniform(-np.pi, np.pi, size=(samples, 3, 3, 30))
    return amplitude * np.exp(1j * phase)


def test_movement_api_is_exposed_at_package_root() -> None:
    assert public_extract_video_motion_reference is extract_video_motion_reference
    assert public_separate_iva_views is separate_iva_views
    assert public_separate_ntf_views is separate_ntf_views
    assert callable(public_run_movement_enhancement)


def test_rx_ratio_motion_cancels_common_phase_and_uses_temporal_changes() -> None:
    csi = synthetic_csi()
    offset = np.exp(1j * np.linspace(-4 * np.pi, 6 * np.pi, len(csi)))[:, None, None, None]

    original = extract_feature_views(csi, "rx_ratio_motion")[0]
    shifted = extract_feature_views(csi * offset, "rx_ratio_motion")[0]

    assert original.data.shape == (len(csi), 90)
    assert np.allclose(original.data, shifted.data, atol=1e-12)
    assert np.allclose(original.data[0, 0::3], 0.0)
    assert np.allclose(original.data[0, 1::3], 0.0)
    assert np.allclose(original.data[0, 2::3], 1.0)
    assert original.feature_names[0].startswith("dtime_")


def test_iva_l_sos_recovers_two_multiview_sources() -> None:
    rng = np.random.default_rng(11)
    samples = 1200
    time = np.arange(samples) / 200.0
    sources = np.column_stack((np.sin(2 * np.pi * 1.1 * time), np.sign(np.sin(2 * np.pi * 0.43 * time))))
    views = [sources @ rng.normal(size=(2, 2)).T + 0.03 * rng.normal(size=sources.shape) for _ in range(4)]

    result = separate_iva_views(views, iva_runs=2, max_iter=128, variant="iva_l_sos", n_components=2)
    correlation = np.abs(np.corrcoef(sources.T, result.components.T)[:2, 2:])
    rows, columns = linear_sum_assignment(-correlation)

    assert result.components.shape == (samples, 2)
    assert np.median(correlation[rows, columns]) > 0.75
    assert result.convergence["variant"] == "iva_l_sos"


def test_nonnegative_cp_updates_recover_rank_two_temporal_factors() -> None:
    rng = np.random.default_rng(5)
    time = np.linspace(0, 8, 500)
    a = np.column_stack((0.1 + np.sin(time) ** 2, 0.1 + np.cos(0.37 * time) ** 4))
    b = rng.random((5, 2)) + 0.2
    c = rng.random((6, 2)) + 0.2
    tensor = np.einsum("tr,br,vr->tbv", a, b, c)

    factors, loss, _ = _cp_mu(tensor, 2, seed=3, max_iter=500, tol=1e-8)
    correlation = np.abs(np.corrcoef(a.T, factors[0].T)[:2, 2:])
    rows, columns = linear_sum_assignment(-correlation)

    assert loss < 0.02
    assert np.min(correlation[rows, columns]) > 0.9


def test_ntf_alignment_medoid_and_exact_reproducibility() -> None:
    similarity = np.array(((1.0, 0.8, 0.5), (0.8, 1.0, 0.9), (0.5, 0.9, 1.0)))
    assert reproducible_medoid_index(similarity) == 1

    rng = np.random.default_rng(2)
    time = np.arange(600) / 100.0
    sources = np.column_stack((np.sin(2 * np.pi * time), np.sin(2 * np.pi * 3 * time)))
    views = [sources @ rng.normal(size=(2, 8)) + 0.05 * rng.normal(size=(600, 8)) for _ in range(4)]
    first = separate_ntf_views(views, 100.0, runs=3, max_iter=60)
    second = separate_ntf_views(views, 100.0, runs=3, max_iter=60)

    assert np.array_equal(first.components, second.components)
    assert first.convergence == second.convergence


def test_roi_motion_extraction_separates_moving_and_stationary_regions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    frames = []
    for index in range(20):
        frame = np.zeros((40, 80, 3), dtype=np.uint8)
        x = 2 + index
        frame[10:20, x:x + 6] = 255
        frame[10:20, 50:56] = 80
        frames.append(frame)
    monkeypatch.setattr(movement.iio, "imiter", lambda *_args, **_kwargs: iter(frames))
    monkeypatch.setattr(movement, "_save_roi_overlay", lambda *_args, **_kwargs: None)
    rois = [
        VideoROI("clip", 1, "walk", 0.0, 0.0, 0.5, 1.0),
        VideoROI("clip", 2, "stationary", 0.6, 0.0, 0.9, 1.0),
    ]

    result = extract_video_motion_reference(tmp_path / "clip.mp4", rois, "clip", output_dir=tmp_path)

    assert result.raw_energy[:, 0].sum() > 20 * result.raw_energy[:, 1].sum()
    assert (tmp_path / "video_motion_reference.npz").exists()
    assert np.isfinite(result.processed_energy).all()


def test_assignment_alignment_and_circular_shift_test_are_deterministic() -> None:
    fs = 100.0
    time = np.arange(400) / fs
    refs = np.column_stack((np.exp(-((time - 0.8) / 0.12) ** 2), np.sin(2 * np.pi * 1.7 * time) ** 2))
    envelopes = refs[:, ::-1].copy()

    scores, correlations, _ = assignment_score_matrix(envelopes, refs, fs)
    rows, columns = linear_sum_assignment(-scores)
    first = circular_shift_assignment_pvalue(envelopes, refs, fs, 39, seed=17)
    second = circular_shift_assignment_pvalue(envelopes, refs, fs, 39, seed=17)

    assert columns.tolist() == [1, 0]
    assert np.min(correlations[rows, columns]) > 0.99
    assert first == second
    assert 0 < first <= 0.05
