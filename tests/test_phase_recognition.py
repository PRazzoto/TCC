from __future__ import annotations

import inspect
import zipfile
from pathlib import Path

import numpy as np

from wimans_pipeline.phase_recognition import (
    build_phase_fusion_feature_matrix,
    extract_phase_motion_signatures,
    load_complex_csi,
    phase_candidate_configs,
    phase_motion_tensors,
)


def synthetic_csi(samples: int = 300, seed: int = 91) -> np.ndarray:
    rng = np.random.default_rng(seed)
    amplitude = np.exp(
        rng.normal(0.0, 0.05, size=(samples, 3, 3, 30))
    )
    phase = rng.uniform(-np.pi, np.pi, size=(samples, 3, 3, 30))
    return amplitude * np.exp(1j * phase)


def test_phase_motion_is_invariant_to_common_phase_and_linear_slope() -> None:
    csi = synthetic_csi()
    time = np.linspace(-4.0, 7.0, len(csi))
    subcarrier = np.arange(30, dtype=float)
    nuisance = np.exp(
        1j
        * (
            time[:, None, None, None]
            + 0.03
            * np.sin(time)[:, None, None, None]
            * subcarrier[None, None, None, :]
        )
    )
    first = phase_motion_tensors(csi)
    shifted = phase_motion_tensors(csi * nuisance)
    assert len(first) == 4
    for original, changed in zip(first, shifted):
        assert np.allclose(original, changed, atol=1e-12)


def test_phase_signature_is_finite_and_has_baseline_schema() -> None:
    csi = synthetic_csi(samples=512)
    rx, adjacent, rx_increment, adjacent_increment, names = (
        extract_phase_motion_signatures(csi)
    )
    assert rx.shape == adjacent.shape == rx_increment.shape == (561,)
    assert adjacent_increment.shape == (561,)
    assert len(names) == 561
    assert np.isfinite(rx).all()
    assert np.isfinite(adjacent).all()
    assert np.isfinite(rx_increment).all()
    assert np.isfinite(adjacent_increment).all()
    assert len(phase_candidate_configs()) == 60


def test_phase_feature_builder_has_no_activity_parameter() -> None:
    parameters = inspect.signature(
        build_phase_fusion_feature_matrix
    ).parameters
    assert "labels" not in parameters
    assert "activities" not in parameters


def test_local_wimans_mat_loads_complex_csi() -> None:
    csi = load_complex_csi(Path("data/ACT_10_9/act_10_9.mat"))
    assert csi.shape == (2918, 3, 3, 30)
    assert np.iscomplexobj(csi)


def test_single_entry_zip_with_mat_suffix_is_supported(
    tmp_path: Path,
) -> None:
    source = Path("data/ACT_10_9/act_10_9.mat")
    wrapped = tmp_path / source.name
    with zipfile.ZipFile(wrapped, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(source, arcname=source.name)
    direct = load_complex_csi(source)
    loaded = load_complex_csi(wrapped)
    np.testing.assert_array_equal(loaded, direct)
