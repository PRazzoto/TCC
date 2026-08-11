from __future__ import annotations

import inspect

import numpy as np

from wimans_pipeline.unsupervised_confidence import (
    align_partition,
    fixed_activity_clusters_with_confidence,
)


def test_partition_alignment_uses_overlap_and_recovers_reference_ids() -> None:
    reference = np.array([0, 0, 1, 1, 2, 2])
    permuted = np.array([2, 2, 0, 0, 1, 1])
    assert np.array_equal(align_partition(reference, permuted), reference)


def test_partition_alignment_rejects_mismatched_shapes() -> None:
    try:
        align_partition(np.array([0, 1]), np.array([0]))
    except ValueError as exc:
        assert "identical shapes" in str(exc)
    else:
        raise AssertionError("Expected mismatched partitions to fail")


def test_confidence_api_is_structurally_label_free() -> None:
    parameters = inspect.signature(fixed_activity_clusters_with_confidence).parameters
    assert "labels" not in parameters
    assert "activities" not in parameters
