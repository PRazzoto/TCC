from __future__ import annotations

import csv
import json
import math
import platform
import struct
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.optimize import linear_sum_assignment
from scipy.signal import butter, filtfilt, periodogram
from sklearn.decomposition import FastICA, PCA
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .fair_comparison import (
    correlation_grouped_features,
    histogram_mutual_information,
    load_dataset,
    relative_reconstruction_error,
    winsorize_streams,
)

N_COMPONENTS = 3
DEFAULT_METHODS = ("pca", "fastica", "correlation_grouped_ica", "sobi")
DEFAULT_LAG_MS = (25, 50, 100, 200, 400)
ACTIVITIES = ("stand_up", "walk")
TIMELINE_COLUMNS = (
    "recording",
    "person_slot",
    "location",
    "activity",
    "start_s",
    "end_s",
    "confidence",
    "notes",
)


@dataclass(frozen=True)
class PilotConfig:
    methods: tuple[str, ...] = DEFAULT_METHODS
    seeds: tuple[int, ...] = tuple(range(20))
    lag_ms: tuple[int, ...] = DEFAULT_LAG_MS
    winsor_lower: float = 1.0
    winsor_upper: float = 99.0
    lowpass_hz: float = 10.0
    filter_order: int = 4
    n_components: int = N_COMPONENTS
    consensus_corr_threshold: float = 0.70
    min_txrx_views: int = 2
    envelope_window_ms: int = 100
    permutations: int = 199
    sync_offset_s: float = 0.0


@dataclass(frozen=True)
class ViewSpec:
    name: str
    view_type: str
    indices: tuple[int, ...]
    txrx_pair: str | None = None


@dataclass
class Candidate:
    candidate_id: str
    method: str
    view_name: str
    view_type: str
    txrx_pair: str | None
    seed: int | None
    components: np.ndarray | None
    reconstruction_error: float | None
    converged: bool
    status: str = "ok"
    warning: str = ""


@dataclass
class ConsensusGroup:
    method: str
    group_id: int
    medoid_id: str
    component: np.ndarray
    member_ids: tuple[str, ...]
    unique_views: int
    txrx_views: int
    median_abs_correlation: float
    spectral_correlation: float
    accepted: bool
    rejection_reason: str = ""


def preprocess_streams(
    amplitude: np.ndarray,
    fs_hz: float,
    lower: float = 1.0,
    upper: float = 99.0,
    cutoff_hz: float = 10.0,
    order: int = 4,
) -> np.ndarray:
    """Apply the fixed label-blind preprocessing to every CSI stream."""
    if amplitude.ndim != 2 or amplitude.shape[0] < 10:
        raise ValueError("amplitude must be a samples-by-streams matrix")
    if not 0 < cutoff_hz < fs_hz / 2:
        raise ValueError("low-pass cutoff must be between zero and Nyquist")
    clipped = winsorize_streams(np.asarray(amplitude, dtype=float), lower, upper)
    normalized = StandardScaler().fit_transform(clipped)
    b, a = butter(order, cutoff_hz / (0.5 * fs_hz), btype="low")
    return filtfilt(b, a, normalized, axis=0)


def build_candidate_views(n_streams: int) -> list[ViewSpec]:
    """Build the all-stream, nine Tx-Rx, and three stratified views."""
    if n_streams != 270:
        raise ValueError(f"Expected 270 flattened streams (9 Tx-Rx x 30 subcarriers), got {n_streams}")
    views = [ViewSpec("all_streams", "all", tuple(range(n_streams)))]
    for pair in range(9):
        start = pair * 30
        views.append(
            ViewSpec(
                name=f"txrx_{pair + 1}",
                view_type="txrx_pair",
                indices=tuple(range(start, start + 30)),
                txrx_pair=f"txrx_{pair + 1}",
            )
        )
    for stratum in range(3):
        indices = tuple(pair * 30 + sub for pair in range(9) for sub in range(stratum, 30, 3))
        views.append(ViewSpec(f"subcarrier_stratum_{stratum + 1}", "stratified_subcarriers", indices))
    return views


def lag_samples(fs_hz: float, lag_ms: Sequence[int]) -> tuple[int, ...]:
    """Convert fixed physical lags to unique, positive sample lags."""
    return tuple(sorted({max(1, int(round(fs_hz * value / 1000.0))) for value in lag_ms}))


def whiten_three(data: np.ndarray, n_components: int = N_COMPONENTS) -> tuple[np.ndarray, PCA]:
    if data.ndim != 2 or min(data.shape) < n_components:
        raise ValueError("view cannot support the requested whitening dimension")
    model = PCA(n_components=n_components, whiten=True, svd_solver="full")
    whitened = model.fit_transform(data)
    return standardize_components(whitened), model


def standardize_components(components: np.ndarray) -> np.ndarray:
    values = np.asarray(components, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    centered = values - values.mean(axis=0, keepdims=True)
    scale = centered.std(axis=0, keepdims=True)
    if np.any(~np.isfinite(scale)) or np.any(scale < 1e-12):
        raise ValueError("degenerate component")
    return centered / scale


def align_components(reference: np.ndarray, candidate: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hungarian permutation alignment followed by sign correction."""
    ref = standardize_components(reference)
    cand = standardize_components(candidate)
    if ref.shape != cand.shape:
        raise ValueError("reference and candidate must have the same shape")
    corr = np.corrcoef(ref.T, cand.T)[: ref.shape[1], ref.shape[1] :]
    rows, cols = linear_sum_assignment(-np.abs(corr))
    order = cols[np.argsort(rows)]
    signs = np.sign(corr[np.arange(ref.shape[1]), order])
    signs[signs == 0] = 1
    return cand[:, order] * signs, order, signs


def joint_diagonalize(covariances: np.ndarray, tolerance: float = 1e-8, max_sweeps: int = 100) -> np.ndarray:
    """Orthogonally joint-diagonalize symmetric matrices with Jacobi rotations."""
    matrices = np.asarray(covariances, dtype=float).copy()
    if matrices.ndim != 3 or matrices.shape[1] != matrices.shape[2]:
        raise ValueError("covariances must have shape (lags, components, components)")
    n = matrices.shape[1]
    rotation = np.eye(n)
    for _ in range(max_sweeps):
        largest = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                u = matrices[:, p, p] - matrices[:, q, q]
                v = matrices[:, p, q] + matrices[:, q, p]
                gram = np.array([[np.dot(u, u), np.dot(u, v)], [np.dot(u, v), np.dot(v, v)]])
                eigenvalues, eigenvectors = np.linalg.eigh(gram)
                direction = eigenvectors[:, int(np.argmax(eigenvalues))]
                angle = 0.5 * math.atan2(float(direction[1]), float(direction[0]))
                # Equivalent diagonal maxima occur every pi/2; choose the smallest update.
                while angle > math.pi / 4:
                    angle -= math.pi / 2
                while angle < -math.pi / 4:
                    angle += math.pi / 2
                largest = max(largest, abs(angle))
                if abs(angle) <= tolerance:
                    continue
                c, s = math.cos(angle), math.sin(angle)
                jacobi = np.eye(n)
                jacobi[p, p] = jacobi[q, q] = c
                jacobi[p, q], jacobi[q, p] = -s, s
                matrices = np.einsum("ab,kbc,cd->kad", jacobi.T, matrices, jacobi)
                rotation = rotation @ jacobi
        if largest <= tolerance:
            break
    return rotation


def sobi(whitened: np.ndarray, lags: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Second-order blind identification on an already whitened 3-D view."""
    x = standardize_components(whitened)
    covariances = []
    for lag in lags:
        if lag <= 0 or lag >= len(x) - 2:
            continue
        covariance = (x[lag:].T @ x[:-lag]) / (len(x) - lag)
        covariances.append((covariance + covariance.T) / 2.0)
    if not covariances:
        raise ValueError("no SOBI lag is valid for this recording")
    rotation = joint_diagonalize(np.asarray(covariances))
    return standardize_components(x @ rotation), rotation


def separate_view(
    view_data: np.ndarray,
    method: str,
    seed: int,
    lags: Sequence[int],
) -> tuple[np.ndarray, float, bool, str]:
    method = normalize_method(method)
    input_data = view_data
    if method == "correlation_grouped_ica":
        input_data = correlation_grouped_features(view_data, n_groups=min(9, view_data.shape[1]))
    whitened, whitening = whiten_three(input_data)
    if method == "pca":
        components = whitened
        reconstructed_white = whitened
        converged, message = True, ""
    elif method in {"fastica", "correlation_grouped_ica"}:
        model = FastICA(
            n_components=N_COMPONENTS,
            whiten=False,
            random_state=seed,
            max_iter=2000,
            tol=1e-4,
            fun="logcosh",
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            components = model.fit_transform(whitened)
        reconstructed_white = model.inverse_transform(components)
        converged = int(model.n_iter_) < int(model.max_iter)
        message = " | ".join(str(item.message) for item in caught)
    elif method == "sobi":
        components, rotation = sobi(whitened, lags)
        reconstructed_white = components @ rotation.T
        converged, message = True, ""
    else:  # pragma: no cover - guarded by normalize_method
        raise ValueError(method)
    reconstructed = whitening.inverse_transform(reconstructed_white)
    error = relative_reconstruction_error(input_data, reconstructed)
    return standardize_components(components), error, converged, message


def normalize_method(method: str) -> str:
    value = method.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {"ica": "fastica", "correlation_grouped_ica": "correlation_grouped_ica"}
    value = aliases.get(value, value)
    if value not in DEFAULT_METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {', '.join(DEFAULT_METHODS)}")
    return value


def generate_candidates(
    preprocessed: np.ndarray,
    fs_hz: float,
    config: PilotConfig,
) -> list[Candidate]:
    candidates: list[Candidate] = []
    lags = lag_samples(fs_hz, config.lag_ms)
    for method_value in config.methods:
        method = normalize_method(method_value)
        method_seeds: Iterable[int | None] = config.seeds if method == "fastica" else (0,)
        for view in build_candidate_views(preprocessed.shape[1]):
            for seed_value in method_seeds:
                seed = int(seed_value or 0)
                candidate_id = f"{method}__{view.name}__seed_{seed:02d}"
                try:
                    components, error, converged, message = separate_view(
                        preprocessed[:, view.indices], method, seed, lags
                    )
                    status = "ok" if converged and np.all(np.isfinite(components)) else "unstable"
                    candidates.append(
                        Candidate(candidate_id, method, view.name, view.view_type, view.txrx_pair, seed, components,
                                  error, converged, status, message)
                    )
                except Exception as exc:
                    candidates.append(
                        Candidate(candidate_id, method, view.name, view.view_type, view.txrx_pair, seed, None,
                                  None, False, "failed", f"{type(exc).__name__}: {exc}")
                    )
    return candidates


def component_spectral_correlation(a: np.ndarray, b: np.ndarray) -> float:
    sa = np.abs(np.fft.rfft(a - np.mean(a))) ** 2
    sb = np.abs(np.fft.rfft(b - np.mean(b))) ** 2
    if sa.std() < 1e-12 or sb.std() < 1e-12:
        return 0.0
    return abs(float(np.corrcoef(sa, sb)[0, 1]))


def medoid_index(similarity: np.ndarray) -> int:
    matrix = np.asarray(similarity, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise ValueError("similarity must be a non-empty square matrix")
    return int(np.argmax(np.mean(matrix, axis=1)))


def _extract_consensus_full(
    candidates: Sequence[Candidate],
    method: str,
    corr_threshold: float = 0.70,
    min_txrx_views: int = 2,
    max_groups: int = N_COMPONENTS,
) -> tuple[list[ConsensusGroup], list[dict[str, Any]], list[ConsensusGroup]]:
    """Align candidates, cluster reproducible components, and return stable medoids."""
    usable = [
        item for item in candidates
        if item.method == method and item.status == "ok" and item.components is not None
    ]
    if not usable:
        return [], [], []
    reference = next((item for item in usable if item.view_name == "all_streams"), usable[0])
    nodes: list[dict[str, Any]] = []
    for item in usable:
        try:
            aligned, order, signs = align_components(reference.components, item.components)
        except ValueError:
            continue
        for slot in range(aligned.shape[1]):
            nodes.append(
                {
                    "node_id": f"{item.candidate_id}__component_{int(order[slot]) + 1}",
                    "candidate_id": item.candidate_id,
                    "component_slot": slot,
                    "original_component": int(order[slot]),
                    "sign": int(signs[slot]),
                    "view_name": item.view_name,
                    "view_type": item.view_type,
                    "txrx_pair": item.txrx_pair,
                    "signal": aligned[:, slot],
                }
            )
    if not nodes:
        return [], [], []
    signals = np.column_stack([node["signal"] for node in nodes])
    similarity = np.abs(np.corrcoef(signals, rowvar=False))
    similarity = np.nan_to_num(similarity, nan=0.0)
    np.fill_diagonal(similarity, 1.0)
    spectra = np.abs(np.fft.rfft(signals - signals.mean(axis=0, keepdims=True), axis=0)) ** 2
    spectral_similarity = np.abs(np.corrcoef(spectra, rowvar=False))
    spectral_similarity = np.nan_to_num(spectral_similarity, nan=0.0)
    np.fill_diagonal(spectral_similarity, 1.0)
    if len(nodes) == 1:
        labels = np.ones(1, dtype=int)
    else:
        condensed = squareform(np.clip(1.0 - similarity, 0.0, 2.0), checks=False)
        labels = fcluster(linkage(condensed, method="average"), t=1.0 - corr_threshold, criterion="distance")
    groups: list[ConsensusGroup] = []
    for raw_group in sorted(np.unique(labels)):
        member_indices = np.flatnonzero(labels == raw_group)
        sub_similarity = similarity[np.ix_(member_indices, member_indices)]
        local_medoid = medoid_index(sub_similarity)
        medoid_node_index = int(member_indices[local_medoid])
        member_nodes = [nodes[int(index)] for index in member_indices]
        unique_views = len({node["view_name"] for node in member_nodes})
        txrx_views = len({node["txrx_pair"] for node in member_nodes if node["txrx_pair"]})
        peer_indices = member_indices[member_indices != medoid_node_index]
        median_corr = (
            float(np.median(similarity[medoid_node_index, peer_indices])) if len(peer_indices) else 1.0
        )
        spectral = (
            float(np.median(spectral_similarity[medoid_node_index, peer_indices])) if len(peer_indices) else 1.0
        )
        accepted = txrx_views >= min_txrx_views
        reason = "" if accepted else f"recurs in {txrx_views} Tx-Rx views; requires {min_txrx_views}"
        groups.append(
            ConsensusGroup(
                method=method,
                group_id=int(raw_group),
                medoid_id=nodes[medoid_node_index]["node_id"],
                component=nodes[medoid_node_index]["signal"],
                member_ids=tuple(node["node_id"] for node in member_nodes),
                unique_views=unique_views,
                txrx_views=txrx_views,
                median_abs_correlation=median_corr,
                spectral_correlation=spectral,
                accepted=accepted,
                rejection_reason=reason,
            )
        )
    groups.sort(key=lambda group: (group.accepted, group.txrx_views, group.unique_views,
                                   len(group.member_ids), group.median_abs_correlation), reverse=True)
    accepted_groups = [group for group in groups if group.accepted][:max_groups]
    accepted_ids = {group.group_id for group in accepted_groups}
    for group in groups:
        if group.accepted and group.group_id not in accepted_ids:
            group.accepted = False
            group.rejection_reason = f"ranked below the top {max_groups} reproducible groups"
    similarity_rows = []
    for i, left in enumerate(nodes):
        for j in range(i, len(nodes)):
            similarity_rows.append(
                {
                    "method": method,
                    "left_component": left["node_id"],
                    "right_component": nodes[j]["node_id"],
                    "abs_temporal_correlation": float(similarity[i, j]),
                    "spectral_correlation": float(spectral_similarity[i, j]),
                }
            )
    return accepted_groups, similarity_rows, groups


def extract_consensus(
    candidates: Sequence[Candidate],
    method: str,
    corr_threshold: float = 0.70,
    min_txrx_views: int = 2,
    max_groups: int = N_COMPONENTS,
) -> tuple[list[ConsensusGroup], list[dict[str, Any]]]:
    """Public consensus API; rejected groups remain excluded from the signal output."""
    accepted, similarity_rows, _ = _extract_consensus_full(
        candidates, method, corr_threshold, min_txrx_views, max_groups
    )
    return accepted, similarity_rows


def load_timeline(path: Path, recording: str, duration_s: float, sync_offset_s: float = 0.0) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = [column for column in TIMELINE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"timeline is missing columns: {', '.join(missing)}")
    frame = frame.loc[frame["recording"].astype(str) == recording].copy()
    if frame.empty:
        raise ValueError(f"timeline has no rows for {recording}")
    for column in ("start_s", "end_s", "confidence"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame["start_s"] += sync_offset_s
    frame["end_s"] += sync_offset_s
    if (frame["start_s"] < 0).any() or (frame["end_s"] <= frame["start_s"]).any():
        raise ValueError("timeline contains invalid intervals after synchronization")
    tolerance = 1.0 / 20.0
    if (frame["end_s"] > duration_s + tolerance).any():
        raise ValueError("timeline extends beyond the CSI recording")
    return frame


def interval_mask(times: np.ndarray, timeline: pd.DataFrame, activity: str) -> np.ndarray:
    mask = np.zeros(len(times), dtype=bool)
    for row in timeline.loc[timeline["activity"] == activity].itertuples():
        mask |= (times >= float(row.start_s)) & (times <= float(row.end_s))
    return mask


def negative_control_mask(times: np.ndarray, timeline: pd.DataFrame) -> np.ndarray:
    """Return times at which every annotated participant is stationary."""
    people = sorted(timeline["person_slot"].unique())
    mask = np.ones(len(times), dtype=bool)
    for person in people:
        rows = timeline.loc[(timeline["person_slot"] == person) & (timeline["activity"] == "stationary")]
        person_mask = np.zeros(len(times), dtype=bool)
        for row in rows.itertuples():
            person_mask |= (times >= float(row.start_s)) & (times <= float(row.end_s))
        mask &= person_mask
    return mask


def motion_envelope(component: np.ndarray, fs_hz: float, window_ms: int = 100) -> np.ndarray:
    """Fixed squared-energy moving average used for every method and baseline."""
    signal = standardize_components(np.asarray(component))[:, 0]
    window = max(1, int(round(fs_hz * window_ms / 1000.0)))
    kernel = np.ones(window, dtype=float) / window
    envelope = np.convolve(signal**2, kernel, mode="same")
    return (envelope - envelope.min()) / (np.ptp(envelope) + 1e-12)


def lagged_dependence(components: np.ndarray, lags: Sequence[int]) -> float:
    x = standardize_components(components)
    values = []
    for lag in lags:
        if lag <= 0 or lag >= len(x) - 2:
            continue
        covariance = (x[lag:].T @ x[:-lag]) / (len(x) - lag)
        offdiag = covariance[~np.eye(covariance.shape[0], dtype=bool)]
        values.extend(np.abs(offdiag).tolist())
    return float(np.mean(values)) if values else math.nan


def component_activity_metrics(
    envelope: np.ndarray,
    times: np.ndarray,
    timeline: pd.DataFrame,
    fs_hz: float,
) -> dict[str, float]:
    stand_mask = interval_mask(times, timeline, "stand_up")
    walk_mask = interval_mask(times, timeline, "walk")
    negative_mask = negative_control_mask(times, timeline)
    stand_rows = timeline.loc[timeline["activity"] == "stand_up"]
    stand_onset = float(stand_rows["start_s"].min())
    derivative = np.gradient(envelope)
    search = (times >= max(0.0, stand_onset - 0.5)) & (times <= stand_onset + 0.75)
    predicted_onset = float(times[np.flatnonzero(search)[np.argmax(derivative[search])]]) if search.any() else math.nan
    onset_error = abs(predicted_onset - stand_onset) if math.isfinite(predicted_onset) else math.nan
    total_energy = float(np.sum(envelope) + 1e-12)
    stand_concentration = float(np.sum(envelope[stand_mask]) / total_energy)
    if walk_mask.any() and (~walk_mask).any():
        walk_auc = float(roc_auc_score(walk_mask.astype(int), envelope))
        walk_ap = float(average_precision_score(walk_mask.astype(int), envelope))
    else:
        walk_auc = walk_ap = math.nan
    walk_signal = envelope[walk_mask]
    if len(walk_signal) > 8:
        frequencies, power = periodogram(walk_signal, fs=fs_hz)
        band = (frequencies >= 0.5) & (frequencies <= 3.0)
        periodicity = float(np.sum(power[band]) / (np.sum(power[frequencies > 0]) + 1e-12))
    else:
        periodicity = math.nan
    active_energy = float(np.mean(envelope[stand_mask | walk_mask])) if (stand_mask | walk_mask).any() else 0.0
    negative_energy = float(np.mean(envelope[negative_mask])) if negative_mask.any() else math.nan
    leakage = negative_energy / (active_energy + 1e-12) if math.isfinite(negative_energy) else math.nan
    leakage_quality = float(np.clip(1.0 - leakage, 0.0, 1.0)) if math.isfinite(leakage) else 0.0
    stand_score = 0.4 * math.exp(-onset_error / 0.25) + 0.4 * stand_concentration + 0.2 * leakage_quality
    walk_score = (
        0.3 * finite_or(walk_auc, 0.0)
        + 0.3 * finite_or(walk_ap, 0.0)
        + 0.2 * finite_or(periodicity, 0.0)
        + 0.2 * leakage_quality
    )
    return {
        "stand_up_onset_error_s": onset_error,
        "stand_up_predicted_onset_s": predicted_onset,
        "stand_up_energy_concentration": stand_concentration,
        "walking_roc_auc": walk_auc,
        "walking_average_precision": walk_ap,
        "walking_periodicity": periodicity,
        "negative_control_leakage": leakage,
        "stand_up_score": stand_score,
        "walk_score": walk_score,
    }


def assign_activities(metric_rows: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], np.ndarray, float]:
    if len(metric_rows) < 2:
        return [], np.empty((len(metric_rows), 2)), math.nan
    matrix = np.asarray([[row["stand_up_score"], row["walk_score"]] for row in metric_rows], dtype=float)
    rows, columns = linear_sum_assignment(-matrix)
    assignments = []
    for row, column in zip(rows, columns):
        assignments.append(
            {
                "component_index": int(metric_rows[row]["component_index"]),
                "activity": ACTIVITIES[int(column)],
                "score": float(matrix[row, column]),
            }
        )
    return assignments, matrix, float(matrix[rows, columns].sum())


def circular_shift_pvalue(
    envelopes: Sequence[np.ndarray],
    times: np.ndarray,
    timeline: pd.DataFrame,
    fs_hz: float,
    observed_score: float,
    permutations: int,
    seed: int = 20260721,
) -> float:
    if permutations <= 0 or not math.isfinite(observed_score):
        return math.nan
    rng = np.random.default_rng(seed)
    minimum = max(1, int(round(0.25 * fs_hz)))
    maximum = len(times) - minimum
    if maximum <= minimum:
        return math.nan
    null_scores = []
    for _ in range(permutations):
        shift = int(rng.integers(minimum, maximum))
        shifted = [np.roll(envelope, -shift) for envelope in envelopes]
        rows = []
        for index, envelope in enumerate(shifted):
            row = component_activity_metrics(envelope, times, timeline, fs_hz)
            row["component_index"] = index
            rows.append(row)
        _, _, score = assign_activities(rows)
        null_scores.append(score)
    return float((1 + np.sum(np.asarray(null_scores) >= observed_score)) / (permutations + 1))


def mp4_duration_seconds(path: Path) -> float:
    """Read the MP4 movie-header duration without an external video dependency."""
    data = path.read_bytes()

    def walk(start: int, end: int) -> float | None:
        position = start
        while position + 8 <= end:
            size, atom_type = struct.unpack(">I4s", data[position : position + 8])
            header = 8
            if size == 1:
                size = int(struct.unpack(">Q", data[position + 8 : position + 16])[0])
                header = 16
            elif size == 0:
                size = end - position
            if size < header or position + size > end:
                break
            if atom_type == b"mvhd":
                version = data[position + header]
                offset = position + header + (20 if version == 1 else 12)
                timescale = struct.unpack(">I", data[offset : offset + 4])[0]
                duration_format, duration_size = (">Q", 8) if version == 1 else (">I", 4)
                duration = struct.unpack(duration_format, data[offset + 4 : offset + 4 + duration_size])[0]
                return float(duration / timescale)
            if atom_type in {b"moov", b"trak", b"mdia"}:
                result = walk(position + header, position + size)
                if result is not None:
                    return result
            position += size
        return None

    duration = walk(0, len(data))
    if duration is None:
        raise ValueError(f"No mvhd duration found in {path}")
    return duration


def run_multiuser_pilot(
    label: str,
    timeline_path: Path,
    methods: Sequence[str],
    output_dir: Path,
    repo_root: Path,
    seeds: int = 20,
    permutations: int = 199,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    normalized_methods = tuple(normalize_method(method) for method in methods)
    config = PilotConfig(methods=normalized_methods, seeds=tuple(range(seeds)), permutations=permutations)
    dataset = load_dataset(repo_root / "data", label)
    duration_s = float((dataset.timestamps[-1] - dataset.timestamps[0]) / 1_000_000.0)
    video_matches = sorted((repo_root / "data").glob(f"**/{label}.mp4"))
    if len(video_matches) != 1:
        raise FileNotFoundError(f"Expected exactly one MP4 for {label}; found {len(video_matches)}")
    video_duration_s = mp4_duration_seconds(video_matches[0])
    preprocessed = preprocess_streams(
        dataset.amplitude_flat,
        dataset.fs_hz,
        config.winsor_lower,
        config.winsor_upper,
        config.lowpass_hz,
        config.filter_order,
    )
    candidates = generate_candidates(preprocessed, dataset.fs_hz, config)
    # Ground truth is deliberately unavailable until every separator candidate exists.
    timeline = load_timeline(timeline_path, label, duration_s, config.sync_offset_s)
    times = np.arange(len(preprocessed), dtype=float) / dataset.fs_hz
    all_groups: dict[str, list[ConsensusGroup]] = {}
    all_group_diagnostics: dict[str, list[ConsensusGroup]] = {}
    all_similarity_rows: list[dict[str, Any]] = []
    for method in normalized_methods:
        groups, similarity_rows, diagnostics = _extract_consensus_full(
            candidates, method, config.consensus_corr_threshold, config.min_txrx_views
        )
        all_groups[method] = groups
        all_group_diagnostics[method] = diagnostics
        all_similarity_rows.extend(similarity_rows)

    candidate_metadata_path = output_dir / "candidate_metadata.csv"
    write_csv(candidate_metadata_path, [candidate_to_row(item) for item in candidates])
    raw_candidate_paths: dict[str, Path] = {}
    for method in normalized_methods:
        arrays = {
            item.candidate_id: item.components
            for item in candidates
            if item.method == method and item.components is not None
        }
        raw_path = output_dir / f"raw_candidates_{method}.npz"
        np.savez_compressed(raw_path, **arrays)
        raw_candidate_paths[f"raw_candidates_{method}"] = raw_path
    similarity_path = output_dir / "aligned_component_similarity.csv"
    write_csv(similarity_path, all_similarity_rows)

    consensus_rows: list[dict[str, Any]] = []
    consensus_signal_rows: dict[str, np.ndarray] = {"time_s": times}
    assignment_matrix_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []
    assignment_rows: list[dict[str, Any]] = []
    stability_rows: list[dict[str, Any]] = []
    method_summaries: dict[str, dict[str, Any]] = {}
    lag_values = lag_samples(dataset.fs_hz, config.lag_ms)
    for method in normalized_methods:
        groups = all_groups[method]
        accepted_ranks = {group.group_id: index for index, group in enumerate(groups)}
        for diagnostic in all_group_diagnostics[method]:
            consensus_rows.append(consensus_to_row(diagnostic, accepted_ranks.get(diagnostic.group_id, -1)))
        components = np.column_stack([group.component for group in groups]) if groups else np.empty((len(times), 0))
        envelopes = [motion_envelope(group.component, dataset.fs_hz, config.envelope_window_ms) for group in groups]
        metric_rows = []
        for index, (group, envelope) in enumerate(zip(groups, envelopes)):
            signal_name = f"{method}_component_{index + 1}"
            consensus_signal_rows[signal_name] = group.component
            consensus_signal_rows[f"{signal_name}_envelope"] = envelope
            row = component_activity_metrics(envelope, times, timeline, dataset.fs_hz)
            row.update({"method": method, "component_index": index, "medoid_id": group.medoid_id})
            metric_rows.append(row)
            validation_rows.append(row.copy())
            stability_rows.append(consensus_to_row(group, index))
        assignments, score_matrix, observed_score = assign_activities(metric_rows)
        assigned_indices = {item["component_index"] for item in assignments}
        for item in assignments:
            item["method"] = method
            assignment_rows.append(item)
        for index in range(len(groups)):
            for activity_index, activity in enumerate(ACTIVITIES):
                assignment_matrix_rows.append(
                    {"method": method, "component_index": index, "activity": activity,
                     "score": float(score_matrix[index, activity_index])}
                )
            if index not in assigned_indices:
                assignment_rows.append(
                    {"method": method, "component_index": index, "activity": "background_or_nuisance", "score": math.nan}
                )
        pvalue = circular_shift_pvalue(
            envelopes, times, timeline, dataset.fs_hz, observed_score, config.permutations
        )
        method_summaries[method] = {
            "accepted_consensus_components": len(groups),
            "assignment_score": observed_score,
            "circular_shift_p_value": pvalue,
            "median_aligned_component_correlation": (
                float(np.median([group.median_abs_correlation for group in groups])) if groups else math.nan
            ),
            "lagged_dependence": lagged_dependence(components, lag_values) if components.shape[1] >= 2 else math.nan,
        }
        stability_rows.append(
            {
                "method": method,
                "component_index": "all",
                "source_group_id": "",
                "medoid_id": "",
                "members": "",
                "unique_views": "",
                "txrx_views": "",
                "median_abs_correlation": method_summaries[method]["median_aligned_component_correlation"],
                "spectral_correlation": "",
                "accepted": True,
                "rejection_reason": "",
                "lagged_dependence": method_summaries[method]["lagged_dependence"],
            }
        )

    # Aggregate CSI is an explicit non-separation baseline evaluated by the same envelope and metrics.
    aggregate_component = standardize_components(np.median(preprocessed, axis=1))[:, 0]
    aggregate_metrics = component_activity_metrics(
        motion_envelope(aggregate_component, dataset.fs_hz, config.envelope_window_ms),
        times,
        timeline,
        dataset.fs_hz,
    )
    aggregate_metrics.update({"method": "aggregate_csi", "component_index": 0, "medoid_id": "median_stream"})
    validation_rows.append(aggregate_metrics)

    paths = {
        **raw_candidate_paths,
        "candidate_metadata": candidate_metadata_path,
        "similarity": similarity_path,
        "consensus_metadata": output_dir / "consensus_metadata.csv",
        "consensus_components": output_dir / "consensus_components.csv",
        "assignment_matrix": output_dir / "component_activity_assignment_matrix.csv",
        "assignments": output_dir / "activity_assignments.csv",
        "validation_metrics": output_dir / "activity_validation_metrics.csv",
        "stability_metrics": output_dir / "stability_independence_metrics.csv",
        "overlay": output_dir / "temporal_overlay.png",
        "report": output_dir / "multiuser_pilot_report.md",
        "pdf_report": output_dir / "multiuser_pilot_report.pdf",
        "manifest": output_dir / "multiuser_pilot_manifest.json",
    }
    write_csv(paths["consensus_metadata"], consensus_rows)
    pd.DataFrame(consensus_signal_rows).to_csv(paths["consensus_components"], index=False)
    write_csv(paths["assignment_matrix"], assignment_matrix_rows)
    write_csv(paths["assignments"], assignment_rows)
    write_csv(paths["validation_metrics"], validation_rows)
    write_csv(paths["stability_metrics"], stability_rows)
    plot_temporal_overlay(paths["overlay"], times, timeline, normalized_methods, all_groups, dataset.fs_hz, config)

    decision = evaluate_decision_gate(method_summaries, validation_rows)
    report = render_report(label, dataset.fs_hz, duration_s, video_duration_s, config, method_summaries,
                           assignment_rows, validation_rows, decision, paths, float(timeline["confidence"].min()))
    paths["report"].write_text(report, encoding="utf-8")
    render_pdf_report(paths["pdf_report"], report, paths["overlay"])
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "label": label,
        "mat_path": str(dataset.mat_path),
        "video_path": str(video_matches[0]),
        "timeline_path": str(timeline_path),
        "timeline_annotation_status": "provisional; frame-accurate human verification required",
        "minimum_timeline_confidence": float(timeline["confidence"].min()),
        "csi_duration_s": duration_s,
        "video_duration_s": video_duration_s,
        "duration_difference_s": video_duration_s - duration_s,
        "time_zero_sync": "recording starts aligned; timeline uses seconds from both file starts",
        "global_sync_offset_s": config.sync_offset_s,
        "sampling_rate_hz": dataset.fs_hz,
        "preprocessing": {
            "signal": "CSI amplitude",
            "winsor_percentiles": [config.winsor_lower, config.winsor_upper],
            "normalization": "z-score per stream",
            "filter": f"zero-phase Butterworth low-pass {config.lowpass_hz} Hz order {config.filter_order}",
            "whitening_dimensions": config.n_components,
        },
        "sobi_lags_ms": list(config.lag_ms),
        "sobi_lags_samples": list(lag_values),
        "seeds": list(config.seeds),
        "views": [asdict(view) for view in build_candidate_views(preprocessed.shape[1])],
        "consensus": {
            "absolute_temporal_correlation_threshold": config.consensus_corr_threshold,
            "minimum_txrx_views": config.min_txrx_views,
            "representative": "medoid",
            "spectral_correlation_role": "secondary diagnostic only",
        },
        "oracle_settings": {
            "n_components": config.n_components,
            "known_dynamic_activities_for_assignment": list(ACTIVITIES),
            "warning": "Three components use oracle knowledge and do not establish three detectable users.",
        },
        "labels_used_during_separation": False,
        "permutations": config.permutations,
        "decision_gate": decision,
        "outputs": {name: str(path) for name, path in paths.items()},
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return paths


def evaluate_decision_gate(method_summaries: dict[str, dict[str, Any]], validation_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    sobi_summary = method_summaries.get("sobi", {})
    fastica_summary = method_summaries.get("fastica", {})
    sobi_rows = [row for row in validation_rows if row["method"] == "sobi"]
    pca_rows = [row for row in validation_rows if row["method"] == "pca"]
    aggregate_rows = [row for row in validation_rows if row["method"] == "aggregate_csi"]
    assignments_significant = finite_or(sobi_summary.get("circular_shift_p_value"), 1.0) < 0.05
    stable = finite_or(sobi_summary.get("median_aligned_component_correlation"), 0.0) >= 0.80
    recurring = int(sobi_summary.get("accepted_consensus_components", 0)) >= 2
    lower_lagged = finite_or(sobi_summary.get("lagged_dependence"), math.inf) < finite_or(
        fastica_summary.get("lagged_dependence"), -math.inf
    )
    sobi_walk = max((finite_or(row["walking_roc_auc"], 0.0) for row in sobi_rows), default=0.0)
    pca_walk = max((finite_or(row["walking_roc_auc"], 0.0) for row in pca_rows), default=0.0)
    aggregate_walk = max((finite_or(row["walking_roc_auc"], 0.0) for row in aggregate_rows), default=0.0)
    sobi_stand = min((finite_or(row["stand_up_onset_error_s"], math.inf) for row in sobi_rows), default=math.inf)
    pca_stand = min((finite_or(row["stand_up_onset_error_s"], math.inf) for row in pca_rows), default=math.inf)
    aggregate_stand = min(
        (finite_or(row["stand_up_onset_error_s"], math.inf) for row in aggregate_rows), default=math.inf
    )
    beats_baselines = sobi_walk > max(pca_walk, aggregate_walk) and sobi_stand < min(pca_stand, aggregate_stand)
    conditions = {
        "two_recurrent_sobi_components": recurring,
        "circular_shift_p_below_0_05": assignments_significant,
        "median_alignment_at_least_0_80": stable,
        "sobi_lower_lagged_dependence_than_fastica": lower_lagged,
        "sobi_walking_auc_and_stand_localization_beat_pca_and_aggregate": beats_baselines,
    }
    return {"proceed_to_act_100_36": all(conditions.values()), "conditions": conditions}


def candidate_to_row(item: Candidate) -> dict[str, Any]:
    return {
        "candidate_id": item.candidate_id,
        "method": item.method,
        "view_name": item.view_name,
        "view_type": item.view_type,
        "txrx_pair": item.txrx_pair or "",
        "seed": item.seed,
        "status": item.status,
        "converged": item.converged,
        "reconstruction_error": item.reconstruction_error,
        "n_samples": len(item.components) if item.components is not None else 0,
        "n_components": item.components.shape[1] if item.components is not None else 0,
        "warning": item.warning,
    }


def consensus_to_row(group: ConsensusGroup, rank: int) -> dict[str, Any]:
    return {
        "method": group.method,
        "component_index": rank,
        "source_group_id": group.group_id,
        "medoid_id": group.medoid_id,
        "members": len(group.member_ids),
        "unique_views": group.unique_views,
        "txrx_views": group.txrx_views,
        "median_abs_correlation": group.median_abs_correlation,
        "spectral_correlation": group.spectral_correlation,
        "accepted": group.accepted,
        "rejection_reason": group.rejection_reason,
        "lagged_dependence": "",
    }


def plot_temporal_overlay(
    path: Path,
    times: np.ndarray,
    timeline: pd.DataFrame,
    methods: Sequence[str],
    groups_by_method: dict[str, list[ConsensusGroup]],
    fs_hz: float,
    config: PilotConfig,
) -> None:
    import matplotlib.pyplot as plt

    rows = max(1, len(methods))
    fig, axes = plt.subplots(rows, 1, figsize=(12, 2.7 * rows), sharex=True, squeeze=False)
    colors = {"stand_up": "#ef8a62", "walk": "#67a9cf", "stationary": "#cccccc"}
    for axis, method in zip(axes[:, 0], methods):
        for activity in ACTIVITIES:
            for row in timeline.loc[timeline["activity"] == activity].itertuples():
                axis.axvspan(row.start_s, row.end_s, color=colors[activity], alpha=0.14)
        for index, group in enumerate(groups_by_method.get(method, [])):
            envelope = motion_envelope(group.component, fs_hz, config.envelope_window_ms)
            axis.plot(times, envelope + 1.15 * index, linewidth=1.0, label=f"component {index + 1}")
        axis.set_title(method)
        axis.set_ylabel("motion envelope")
        axis.grid(alpha=0.2)
        if groups_by_method.get(method):
            axis.legend(loc="upper right", ncol=3, fontsize=8)
    axes[-1, 0].set_xlabel("seconds from recording start")
    fig.suptitle("Consensus motion envelopes with video annotation intervals")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def render_report(
    label: str,
    fs_hz: float,
    csi_duration_s: float,
    video_duration_s: float,
    config: PilotConfig,
    summaries: dict[str, dict[str, Any]],
    assignments: Sequence[dict[str, Any]],
    validation: Sequence[dict[str, Any]],
    decision: dict[str, Any],
    paths: dict[str, Path],
    minimum_timeline_confidence: float,
) -> str:
    summary_rows = [{"method": method, **values} for method, values in summaries.items()]
    return f"""# Multiuser activity-separation pilot: `{label}`

## Result

Decision gate: **{'PROCEED' if decision['proceed_to_act_100_36'] else 'DO NOT PROCEED'}** to `act_100_36`.

This pilot evaluates stable **activity-related components**, not permanent physical user identity. The stationary participant is a negative-control/background source; amplitude-only temporal separation cannot guarantee recovery of that person.

## Synchronization and fixed protocol

- CSI duration: `{csi_duration_s:.6f} s`; MP4 duration: `{video_duration_s:.6f} s`; difference: `{video_duration_s - csi_duration_s:+.6f} s`.
- Global timeline offset: `{config.sync_offset_s:.6f} s` (no offset was required).
- Timeline boundary status: provisional (`minimum confidence={minimum_timeline_confidence:.2f}`); frame-accurate human verification is required before treating activity metrics as final ground truth.
- Sampling rate: `{fs_hz:.6f} Hz`.
- Preprocessing: amplitude, 1/99% winsorization, per-stream z-score, 10 Hz zero-phase Butterworth filter, three-dimensional whitening.
- SOBI lags: `{', '.join(str(value) for value in config.lag_ms)} ms`.
- Separation did not receive activity labels. `n_components=3` and the two-activity assignment are explicit oracle settings.

## Consensus and independence

{markdown_table(summary_rows)}

## Automatic Hungarian activity assignment

{markdown_table(assignments)}

The remaining accepted component, when present, is reported as `background_or_nuisance`. Assignment scores combine stand-up onset and energy, walking ROC-AUC/AP and periodicity, and negative-control leakage. The timeline is used only after separation and consensus extraction.

## Activity validation

{markdown_table(validation)}

## Decision conditions

{markdown_table([{'condition': key, 'passed': value} for key, value in decision['conditions'].items()])}

## Reproducibility

```powershell
python scripts/run_multiuser_pilot.py --label {label} --timeline annotations/{label}_activity_timeline.csv --methods pca fastica correlation_grouped_ica sobi --output-dir results/multiuser_pilot_{label}
```

Machine-readable parameters, seeds, subsets, synchronization, oracle settings, raw candidates, similarities, assignments, and metrics are recorded alongside this report. The temporal overlay is `{paths['overlay'].name}`.
"""


def render_pdf_report(path: Path, report: str, overlay_path: Path) -> None:
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    fixed_date = datetime(2000, 1, 1, tzinfo=timezone.utc)
    with PdfPages(path, metadata={"Title": "Multiuser activity-separation pilot", "CreationDate": fixed_date,
                                  "ModDate": fixed_date}) as pdf:
        lines = report.replace("```powershell", "").replace("```", "").splitlines()
        page_lines = 48
        for start in range(0, len(lines), page_lines):
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(0.06, 0.96, "\n".join(lines[start : start + page_lines]), va="top", ha="left",
                     fontsize=7.5, family="monospace", wrap=True)
            pdf.savefig(fig)
            plt.close(fig)
        image = mpimg.imread(overlay_path)
        fig, axis = plt.subplots(figsize=(11.69, 8.27))
        axis.imshow(image)
        axis.axis("off")
        pdf.savefig(fig)
        plt.close(fig)


def markdown_table(rows: Sequence[dict[str, Any]]) -> str:
    if not rows:
        return "No rows available."
    columns = list(rows[0].keys())
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = []
    for row in rows:
        body.append("| " + " | ".join(format_value(row.get(column)) for column in columns) + " |")
    return "\n".join([header, separator, *body])


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def finite_or(value: Any, fallback: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return fallback
    return result if math.isfinite(result) else fallback


def format_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6f}" if math.isfinite(value) else "N/A"
    return str(value).replace("|", "\\|")
