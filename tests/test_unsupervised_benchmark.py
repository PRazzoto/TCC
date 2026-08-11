from __future__ import annotations

import inspect

import numpy as np

from wimans_pipeline.unsupervised_benchmark import (
    BenchmarkMethod,
    cluster_unlabeled,
    coral_align_to_source,
    extract_motion_signature,
    fit_representation,
    score_clusters,
)
from wimans_pipeline.unsupervised_holdout import fixed_unlabeled_activity_clusters


def synthetic_amplitude(activity_frequency: float, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    samples = 768
    time = np.arange(samples) / 256.0
    spatial = rng.uniform(0.5, 1.5, size=(3, 3, 30))
    motion = np.sin(2 * np.pi * activity_frequency * time)[:, None, None, None]
    noise = rng.normal(scale=0.02, size=(samples, 3, 3, 30))
    return (30.0 + 2.5 * motion * spatial + noise).astype(np.float32)


def test_motion_signature_is_finite_deterministic_and_frequency_sensitive() -> None:
    slow, names = extract_motion_signature(synthetic_amplitude(1.0))
    repeated, repeated_names = extract_motion_signature(synthetic_amplitude(1.0))
    fast, fast_names = extract_motion_signature(synthetic_amplitude(6.0))

    assert np.array_equal(slow, repeated)
    assert names == repeated_names == fast_names
    assert np.isfinite(slow).all()
    assert len(slow) == len(names) > 100
    assert np.linalg.norm(slow - fast) > 1.0


def test_unlabeled_fit_and_cluster_interfaces_cannot_receive_labels() -> None:
    assert "labels" not in inspect.signature(extract_motion_signature).parameters
    assert "labels" not in inspect.signature(fit_representation).parameters
    assert "labels" not in inspect.signature(cluster_unlabeled).parameters
    assert "labels" not in inspect.signature(fixed_unlabeled_activity_clusters).parameters


def test_clustering_is_deterministic_and_scoring_is_separate() -> None:
    rng = np.random.default_rng(11)
    centers = np.eye(3) * 5
    features = np.vstack([center + 0.1 * rng.normal(size=(8, 3)) for center in centers])
    labels = np.repeat(["a", "b", "c"], 8)

    first = cluster_unlabeled(features, clusters=3, seed=5)
    second = cluster_unlabeled(features, clusters=3, seed=5)
    score = score_clusters(labels, first, features, permutations=99, seed=5)

    assert np.array_equal(first, second)
    assert score["adjusted_rand_index"] == 1.0
    assert score["hungarian_accuracy"] == 1.0
    assert score["permutation_p_value"] <= 0.02


def test_representation_and_coral_preserve_shapes_without_labels() -> None:
    rng = np.random.default_rng(13)
    source = rng.normal(size=(36, 20))
    target = 2.0 * rng.normal(size=(36, 20)) + 4.0
    names = tuple(f"stat_{index}" for index in range(20))
    method = BenchmarkMethod("test", ("stat_",), 6)

    transformed, fitted = fit_representation(source, names, method)
    target_transformed = fitted.transform(target)
    aligned = coral_align_to_source(transformed, target_transformed)

    assert transformed.shape == target_transformed.shape == aligned.shape == (36, 6)
    assert np.allclose(np.mean(aligned, axis=0), np.mean(transformed, axis=0), atol=1e-8)


def test_frozen_holdout_embedding_is_deterministic() -> None:
    rng = np.random.default_rng(17)
    features = rng.normal(size=(27, 40))
    names = tuple(
        ("stat_" if index < 20 else "spectrum_") + str(index)
        for index in range(40)
    )

    first_embedding, first_clusters = fixed_unlabeled_activity_clusters(features, names, seed=19)
    second_embedding, second_clusters = fixed_unlabeled_activity_clusters(features, names, seed=19)

    assert np.array_equal(first_embedding, second_embedding)
    assert np.array_equal(first_clusters, second_clusters)
    assert first_embedding.shape == (27, 2)
