from __future__ import annotations

import numpy as np
import pytest

from wimans_pipeline.guided_separation import (
    GuidedPLSConfig,
    guided_pls_predictions,
    purged_interleaved_folds,
    retrained_circular_shift_test,
)


def synthetic_guided_data(samples: int = 90, seed: int = 4) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    time = np.linspace(0, 3, samples, endpoint=False)
    references = np.column_stack((
        np.exp(-((time - 0.9) / 0.28) ** 2),
        0.5 + 0.3 * np.sin(2 * np.pi * 1.4 * time) + 0.15 * np.sin(2 * np.pi * 3.1 * time),
    ))
    mixing = rng.normal(size=(2, 12))
    features = references @ mixing + 0.03 * rng.normal(size=(samples, 12))
    return features, references


def test_purged_interleaved_folds_cover_once_without_local_leakage() -> None:
    folds = purged_interleaved_folds(90, fold_count=5, block_frames=2, purge_frames=1)
    covered = []
    for train, test in folds:
        covered.extend(test)
        assert not np.intersect1d(train, test).size
        for index in test:
            assert not any(abs(int(index) - int(candidate)) <= 1 for candidate in train)
    assert sorted(covered) == list(range(90))


def test_guided_pls_predictions_are_deterministic_and_out_of_fold() -> None:
    features, references = synthetic_guided_data()
    config = GuidedPLSConfig(pls_components=2, bootstrap_runs=19)

    first, first_folds = guided_pls_predictions(features, references, config)
    second, second_folds = guided_pls_predictions(features, references, config)

    assert np.array_equal(first, second)
    assert first_folds == second_folds
    assert first.shape == references.shape
    assert all(np.corrcoef(first[:, index], references[:, index])[0, 1] > 0.9 for index in range(2))


def test_retrained_shift_test_repeats_complete_fit_and_detects_alignment() -> None:
    features, references = synthetic_guided_data()
    config = GuidedPLSConfig(pls_components=2, excluded_shift_ms=250, bootstrap_runs=19)

    summary, null_rows = retrained_circular_shift_test(features, references, 30.0, config)

    assert summary["used_shifts"] == len(null_rows) == 75
    assert summary["p_value"] < 0.05
    assert summary["observed_minimum_target_spearman"] > 0.75
    assert len({row["shift_frames"] for row in null_rows}) == len(null_rows)


def test_invalid_fold_configuration_fails_closed() -> None:
    with pytest.raises(ValueError):
        purged_interleaved_folds(10, fold_count=5, block_frames=1, purge_frames=4)
