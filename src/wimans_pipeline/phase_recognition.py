from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import scipy.io as sio

from .enhanced_pilot import unwrap_mat_object
from .inductive_recognition import (
    EncoderConfig,
    search_few_shot_calibrators,
    search_inductive_recognition,
    search_recognition_scope,
)
from .unsupervised_benchmark import (
    BENCHMARK_SEED,
    extract_motion_signature,
)


MOTION_PREFIXES = (
    "stat_",
    "spectrum_",
    "spectral_",
    "temporal_",
    "correlation_",
)
RX_PAIRS = ((0, 1), (0, 2), (1, 2))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_complex_csi(path: Path) -> np.ndarray:
    """Load one WiMANS raw MAT trace as T x 3 x 3 x 30 complex CSI."""
    with path.open("rb") as handle:
        signature = handle.read(4)
    if signature.startswith(b"PK"):
        # Kaggle's per-file endpoint occasionally returns the requested MAT as
        # a single-entry ZIP while retaining the .mat suffix.
        with zipfile.ZipFile(path) as archive:
            files = [name for name in archive.namelist() if not name.endswith("/")]
            expected = [name for name in files if Path(name).name == path.name]
            if len(expected) != 1:
                raise ValueError(
                    f"expected one wrapped {path.name} entry in {path}; found {files}"
                )
            payload = sio.loadmat(io.BytesIO(archive.read(expected[0])))
    else:
        payload = sio.loadmat(path)
    if "trace" not in payload:
        raise KeyError(f"trace is missing from {path}")
    packets = payload["trace"].flatten()
    csi = np.asarray(
        [unwrap_mat_object(packet["csi"]) for packet in packets]
    )
    if csi.ndim != 4 or csi.shape[1:] != (3, 3, 30):
        raise ValueError(f"unexpected CSI shape in {path}: {csi.shape}")
    if not np.iscomplexobj(csi) or not np.isfinite(csi).all():
        raise ValueError(f"raw CSI is not finite complex data in {path}")
    return np.asarray(csi, dtype=np.complex128)


def _unit_complex(values: np.ndarray) -> np.ndarray:
    magnitude = np.abs(values)
    return values / np.maximum(magnitude, np.finfo(float).eps)


def _circular_reference(values: np.ndarray) -> np.ndarray:
    """Return a stable unit-complex temporal centre for each CSI channel."""
    summed = np.sum(values, axis=0, keepdims=True)
    magnitude = np.abs(summed)
    return np.where(
        magnitude > 1e-12,
        summed / np.maximum(magnitude, 1e-12),
        1.0 + 0.0j,
    )


def _temporal_chord(values: np.ndarray) -> np.ndarray:
    temporal = values[1:] * np.conj(values[:-1])
    chord = np.abs(temporal - 1.0)
    output = np.empty(values.shape, dtype=np.float64)
    output[1:] = chord
    output[0] = chord[0]
    return output


def _centred_chord(values: np.ndarray) -> np.ndarray:
    reference = _circular_reference(values)
    return np.abs(values * np.conj(reference) - 1.0)


def phase_motion_tensors(
    csi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create wrap-safe phase-motion tensors invariant to common phase.

    The receiver-ratio tensors cancel packet-wide phase. The adjacent-subcarrier
    tensors also remove the circular mean differential phase within each packet,
    cancelling a packet-varying linear subcarrier slope. For both constructions,
    one output measures displacement from the recording's circular centre and
    preserves slow motion; the other is the packet-to-packet increment. All
    outputs are chord distances in [0, 2] and match the amplitude tensor shape.
    """
    values = np.asarray(csi, dtype=np.complex128)
    if values.ndim != 4 or values.shape[1:] != (3, 3, 30):
        raise ValueError("CSI must have shape T x 3 x 3 x 30")
    unit = _unit_complex(values)

    rx_motion = np.empty((len(values), 3, 3, 30), dtype=np.float64)
    rx_increment = np.empty_like(rx_motion)
    for tx in range(3):
        for pair_index, (left, right) in enumerate(RX_PAIRS):
            ratio = unit[:, tx, left, :] * np.conj(
                unit[:, tx, right, :]
            )
            rx_motion[:, tx, pair_index, :] = _centred_chord(ratio)
            rx_increment[:, tx, pair_index, :] = _temporal_chord(ratio)

    adjacent = unit[..., 1:] * np.conj(unit[..., :-1])
    circular_mean = np.sum(adjacent, axis=-1, keepdims=True)
    circular_mean = _unit_complex(circular_mean)
    centered = adjacent * np.conj(circular_mean)
    adjacent_motion = np.empty(
        (len(values), 3, 3, 30), dtype=np.float64
    )
    adjacent_increment = np.empty_like(adjacent_motion)
    centred_chord = _centred_chord(centered)
    temporal_chord = _temporal_chord(centered)
    adjacent_motion[..., 1:] = centred_chord
    adjacent_motion[..., 0] = centred_chord[..., 0]
    adjacent_increment[..., 1:] = temporal_chord
    adjacent_increment[..., 0] = temporal_chord[..., 0]
    outputs = (
        rx_motion,
        adjacent_motion,
        rx_increment,
        adjacent_increment,
    )
    if not all(np.isfinite(output).all() for output in outputs):
        raise ValueError("phase motion tensors contain non-finite values")
    return outputs


def extract_phase_motion_signatures(
    csi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
    signatures = [
        extract_motion_signature(tensor)
        for tensor in phase_motion_tensors(csi)
    ]
    names = signatures[0][1]
    if any(current_names != names for _, current_names in signatures[1:]):
        raise ValueError("phase feature schemas differ")
    return *(vector for vector, _ in signatures), names


def _motion_columns(names: Sequence[str]) -> np.ndarray:
    return np.asarray(
        [
            index
            for index, name in enumerate(names)
            if str(name).startswith(MOTION_PREFIXES)
        ],
        dtype=int,
    )


def build_phase_fusion_feature_matrix(
    subset_dir: Path,
    amplitude_feature_matrix: Path,
    selection_csv: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Build aligned amplitude/phase features without accessing activities."""
    with np.load(amplitude_feature_matrix, allow_pickle=False) as archive:
        labels_key = (
            "recording_labels"
            if "recording_labels" in archive.files
            else "labels"
        )
        recording_labels = archive[labels_key].astype(str)
        amplitude_features = archive["features"].astype(np.float64)
        amplitude_names = archive["feature_names"].astype(str)
    selection = pd.read_csv(selection_csv).set_index("label")
    if set(recording_labels) - set(selection.index.astype(str)):
        raise ValueError("feature labels are missing from selection CSV")
    columns = _motion_columns(amplitude_names)
    if len(columns) != 177:
        raise ValueError(f"expected 177 motion features; found {len(columns)}")
    phase_rx: list[np.ndarray] = []
    phase_adjacent: list[np.ndarray] = []
    phase_rx_increment: list[np.ndarray] = []
    phase_adjacent_increment: list[np.ndarray] = []
    raw_rows: list[dict[str, Any]] = []
    signature_names: tuple[str, ...] | None = None
    for index, label in enumerate(recording_labels):
        raw_path = subset_dir / "wifi_csi" / "mat" / f"{label}.mat"
        if not raw_path.exists():
            raise FileNotFoundError(raw_path)
        csi = load_complex_csi(raw_path)
        amplitude_path = subset_dir / str(selection.loc[label, "relative_path"])
        amplitude = np.load(amplitude_path, allow_pickle=False)
        if amplitude.shape != csi.shape or not np.allclose(
            amplitude, np.abs(csi), rtol=2e-6, atol=2e-7
        ):
            raise ValueError(f"raw/amplitude mismatch for {label}")
        (
            rx,
            adjacent,
            rx_increment,
            adjacent_increment,
            names,
        ) = extract_phase_motion_signatures(csi)
        signature_names = names if signature_names is None else signature_names
        if names != signature_names:
            raise ValueError(f"phase feature schema changed for {label}")
        phase_rx.append(rx[columns])
        phase_adjacent.append(adjacent[columns])
        phase_rx_increment.append(rx_increment[columns])
        phase_adjacent_increment.append(adjacent_increment[columns])
        raw_rows.append(
            {
                "label": label,
                "packets": int(len(csi)),
                "raw_mat_bytes": int(raw_path.stat().st_size),
                "raw_mat_sha256": _sha256(raw_path),
                "amplitude_consistent": True,
            }
        )
        if (index + 1) % 50 == 0 or index + 1 == len(recording_labels):
            print(
                f"Extracted phase features {index + 1}/{len(recording_labels)}",
                flush=True,
            )
    assert signature_names is not None
    selected_names = np.asarray(signature_names)[columns]
    amplitude_selected = amplitude_features[:, columns]
    feature_blocks = (
        amplitude_selected,
        np.vstack(phase_rx),
        np.vstack(phase_adjacent),
        np.vstack(phase_rx_increment),
        np.vstack(phase_adjacent_increment),
    )
    feature_names = np.concatenate(
        [
            np.asarray([f"{prefix}__{name}" for name in selected_names])
            for prefix in (
                "amplitude",
                "phase_rx",
                "phase_adjacent",
                "phase_rx_increment",
                "phase_adjacent_increment",
            )
        ]
    )
    features = np.column_stack(feature_blocks)
    if features.shape != (len(recording_labels), 885):
        raise ValueError(f"unexpected fusion shape: {features.shape}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        features=features,
        feature_names=feature_names,
        recording_labels=recording_labels,
        modality_names=np.asarray(
            (
                "amplitude",
                "phase_rx",
                "phase_adjacent",
                "phase_rx_increment",
                "phase_adjacent_increment",
            )
        ),
        modality_width=np.asarray(177, dtype=np.int32),
    )
    provenance_path = output_path.with_name(
        output_path.stem + "_raw_provenance.csv"
    )
    pd.DataFrame(raw_rows).to_csv(
        provenance_path, index=False, lineterminator="\n"
    )
    return {
        "recordings": int(len(recording_labels)),
        "features": int(features.shape[1]),
        "amplitude_features": 177,
        "phase_rx_features": 177,
        "phase_adjacent_features": 177,
        "phase_rx_increment_features": 177,
        "phase_adjacent_increment_features": 177,
        "feature_matrix": output_path,
        "raw_provenance": provenance_path,
    }


def phase_candidate_configs() -> tuple[EncoderConfig, ...]:
    views = (
        "amplitude_only",
        "phase_rx_only",
        "phase_adjacent_only",
        "phase_rx_increment_only",
        "phase_adjacent_increment_only",
        "phase_both",
        "phase_increment_both",
        "amplitude_phase_rx",
        "amplitude_phase_adjacent",
        "amplitude_phase_both",
        "amplitude_phase_increment",
        "amplitude_phase_all",
    )
    configs = [
        EncoderConfig(
            name=f"pca_{view}_{dimensions}",
            view=view,
            kind="pca",
            dimensions=dimensions,
        )
        for view in views
        for dimensions in (8, 12, 16, 24)
    ]
    for view in (
        "phase_rx_only",
        "phase_adjacent_only",
        "phase_both",
    ):
        for dimensions in (16, 24):
            for corruption in (0.10, 0.25):
                configs.append(
                    EncoderConfig(
                        name=(
                            f"denoise_{view}_{dimensions}_drop"
                            f"{int(100 * corruption)}"
                        ),
                        view=view,
                        kind="denoising",
                        dimensions=dimensions,
                        corruption=corruption,
                        noise=0.03,
                        ridge=1.0,
                        reconstruction_mix=0.75,
                    )
                )
    return tuple(configs)


def search_phase_recognition(
    feature_matrix: Path,
    selection_csv: Path,
    output_dir: Path,
    calibration_runs: int = 5,
    calibrator_runs: int = 10,
    seed: int = BENCHMARK_SEED,
) -> dict[str, Path]:
    encoder_outputs = search_inductive_recognition(
        feature_matrix,
        selection_csv,
        output_dir,
        configs=phase_candidate_configs(),
        calibration_runs=calibration_runs,
        seed=seed,
    )
    search_payload = json.loads(
        encoder_outputs["manifest"].read_text(encoding="utf-8")
    )
    encoder = EncoderConfig(**search_payload["chosen_config"])
    calibrator_outputs = search_few_shot_calibrators(
        feature_matrix,
        selection_csv,
        output_dir,
        encoder,
        calibration_runs=calibrator_runs,
        seed=seed,
    )
    calibrator_payload = json.loads(
        calibrator_outputs["manifest"].read_text(encoding="utf-8")
    )
    from .inductive_recognition import CalibratorConfig

    calibrator = CalibratorConfig(
        **calibrator_payload["chosen_calibrator"]
    )
    scope_outputs = search_recognition_scope(
        feature_matrix,
        selection_csv,
        output_dir,
        encoder,
        calibrator,
        calibration_runs=calibrator_runs,
        seed=seed,
    )
    phase_manifest = output_dir / "phase_experiment_manifest.json"
    phase_manifest.write_text(
        json.dumps(
            {
                "study": "development-only amplitude versus phase ablation",
                "candidate_count": len(phase_candidate_configs()),
                "modalities": [
                    "amplitude",
                    "receiver-ratio circular-centred phase motion",
                    "adjacent-subcarrier circular-centred phase motion",
                    "receiver-ratio packet increment",
                    "adjacent-subcarrier packet increment",
                ],
                "raw_complex_csi_used": True,
                "uncalibrated_raw_phase_used_directly": False,
                "common_phase_invariant": True,
                "labels_used_for_feature_extraction": False,
                "holdout_accessed_for_selection": False,
                "chosen_encoder": asdict(encoder),
                "chosen_calibrator": asdict(calibrator),
                "seed": seed,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "encoder_manifest": encoder_outputs["manifest"],
        "calibrator_manifest": calibrator_outputs["manifest"],
        "scope_manifest": scope_outputs["manifest"],
        "phase_manifest": phase_manifest,
    }
