from __future__ import annotations

import inspect

import numpy as np

from wimans_pipeline.unsupervised_refinement import (
    FROZEN_CONSENSUS_MEMBERS,
    coassociation_matrix,
    consensus_from_partitions,
    fixed_consensus_activity_clusters,
)


def test_coassociation_matrix_is_exact_and_symmetric() -> None:
    partitions = [
        np.array([0, 0, 1, 1]),
        np.array([0, 0, 1, 2]),
        np.array([1, 1, 0, 0]),
    ]
    result = coassociation_matrix(partitions)
    assert np.allclose(result, result.T)
    assert np.allclose(np.diag(result), 1.0)
    assert result[0, 1] == 1.0
    assert result[2, 3] == 2.0 / 3.0
    assert result[0, 2] == 0.0


def test_consensus_from_partitions_is_deterministic() -> None:
    partitions = [
        np.repeat(np.arange(9), 3),
        np.repeat(np.arange(9)[::-1], 3),
        np.repeat(np.roll(np.arange(9), 2), 3),
    ]
    distance_a, labels_a = consensus_from_partitions(partitions)
    distance_b, labels_b = consensus_from_partitions(partitions)
    assert np.array_equal(distance_a, distance_b)
    assert np.array_equal(labels_a, labels_b)
    assert len(np.unique(labels_a)) == 9


def test_frozen_refinement_api_cannot_receive_labels() -> None:
    parameters = inspect.signature(fixed_consensus_activity_clusters).parameters
    assert "labels" not in parameters
    assert "activities" not in parameters
    assert [member.name for member in FROZEN_CONSENSUS_MEMBERS] == [
        "motion_knn",
        "motion_local",
        "temporal_isomap",
        "full_knn",
    ]


def test_frozen_consensus_returns_nine_clusters_deterministically() -> None:
    rng = np.random.default_rng(20260722)
    centers = rng.normal(size=(9, 15)) * 3.0
    features = np.vstack([
        center + rng.normal(scale=0.1, size=(4, 15)) for center in centers
    ])
    names = tuple(
        [f"stat_{index}" for index in range(3)]
        + [f"spectrum_{index}" for index in range(3)]
        + [f"spectral_{index}" for index in range(3)]
        + [f"temporal_{index}" for index in range(3)]
        + [f"correlation_{index}" for index in range(3)]
    )
    distance_a, labels_a, members_a = fixed_consensus_activity_clusters(features, names)
    distance_b, labels_b, members_b = fixed_consensus_activity_clusters(features, names)
    assert distance_a.shape == (36, 36)
    assert np.array_equal(distance_a, distance_b)
    assert np.array_equal(labels_a, labels_b)
    assert len(np.unique(labels_a)) == 9
    assert members_a.keys() == members_b.keys()
    for name in members_a:
        assert np.array_equal(members_a[name], members_b[name])
