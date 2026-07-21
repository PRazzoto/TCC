from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio


@dataclass(frozen=True)
class AnnotationRecord:
    label: str
    environment: str
    wifi_band: str
    number_of_users: int
    activities: tuple[str, ...]
    locations: tuple[str, ...]


def find_mat_path(data_dir: str | Path, label: str) -> Path:
    """Find a WiMANS .mat file by label under the local data directory."""
    data_path = Path(data_dir)
    matches = sorted(data_path.glob(f"**/{label}.mat"))
    if not matches:
        raise FileNotFoundError(f"Could not find {label}.mat under {data_path}")
    if len(matches) > 1:
        paths = ", ".join(str(path) for path in matches)
        raise ValueError(f"Multiple .mat files found for {label}: {paths}")
    return matches[0]


def get_annotation(annotation_csv: str | Path, label: str) -> AnnotationRecord:
    """Load the annotation row for a given label."""
    frame = pd.read_csv(annotation_csv)
    rows = frame.loc[frame["label"] == label]
    if rows.empty:
        raise ValueError(f"No annotation row found for label {label}")

    row = rows.iloc[0]
    activities = _compact_user_fields(row, "activity")
    locations = _compact_user_fields(row, "location")

    return AnnotationRecord(
        label=str(row["label"]),
        environment=str(row["environment"]),
        wifi_band=str(row["wifi_band"]),
        number_of_users=int(row["number_of_users"]),
        activities=activities,
        locations=locations,
    )


def load_csi_amplitudes(mat_path: str | Path, trace_key: str = "trace") -> np.ndarray:
    """Load CSI amplitude vectors from a WiMANS MATLAB trace.

    Returns an array where rows are packets over time and columns are flattened
    CSI amplitude features, typically TX x RX x subcarriers.
    """
    mat = sio.loadmat(mat_path)
    if trace_key not in mat:
        available = ", ".join(key for key in mat if not key.startswith("__"))
        raise KeyError(f"Trace key {trace_key!r} not found. Available keys: {available}")

    csi_vectors: list[np.ndarray] = []
    skipped_packets = 0

    for packet in mat[trace_key].flatten():
        try:
            csi = _unwrap_mat_object(packet["csi"])
            amplitude = np.abs(csi).flatten()
        except Exception:
            skipped_packets += 1
            continue

        if amplitude.size:
            csi_vectors.append(amplitude)

    if not csi_vectors:
        raise ValueError(f"No CSI packets could be extracted from {mat_path}")

    data = np.vstack(csi_vectors)
    if skipped_packets:
        print(f"Skipped {skipped_packets} malformed packet(s).")
    return data


def _compact_user_fields(row: pd.Series, suffix: str) -> tuple[str, ...]:
    values: list[str] = []
    for index in range(1, 7):
        value = row.get(f"user_{index}_{suffix}")
        if pd.notna(value) and str(value).strip():
            values.append(str(value))
    return tuple(values)


def _unwrap_mat_object(value: object) -> np.ndarray:
    current = value
    while isinstance(current, np.ndarray) and current.dtype == object:
        current = current[0]
    return np.asarray(current)
