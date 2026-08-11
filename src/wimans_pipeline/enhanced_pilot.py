from __future__ import annotations

import csv
import contextlib
import io
import json
import math
import platform
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.optimize import linear_sum_assignment
from scipy.signal import periodogram, sosfiltfilt, butter
from scipy.ndimage import uniform_filter1d
from sklearn.decomposition import PCA
from sklearn.decomposition import FastICA
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .fair_comparison import relative_reconstruction_error
from .multiuser_pilot import (
    align_components,
    lag_samples,
    load_timeline,
    lagged_dependence,
    mp4_duration_seconds,
    sobi,
    standardize_components,
)

N_COMPONENTS = 3
EDGE_MARGIN_MS = 100
DEFAULT_IVA_RUNS = 20
DEFAULT_PERMUTATIONS = 199


@dataclass(frozen=True)
class ComplexDataset:
    label: str
    mat_path: Path
    csi: np.ndarray
    timestamps: np.ndarray
    fs_hz: float
    duration_s: float


@dataclass(frozen=True)
class FeatureView:
    name: str
    representation: str
    data: np.ndarray
    group_ids: np.ndarray
    feature_names: tuple[str, ...]


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    representation: str
    quality_selection: bool
    separator: str
    primary: bool = False
    legacy_evaluation: bool = False


@dataclass
class SeparationResult:
    components: np.ndarray
    view_components: np.ndarray
    convergence: dict[str, Any]
    reconstruction_error: float | None
    median_view_correlation: float


def experiment_matrix() -> tuple[ExperimentSpec, ...]:
    return (
        ExperimentSpec("E0", "amplitude", False, "sobi", legacy_evaluation=True),
        ExperimentSpec("E1", "amplitude", False, "sobi"),
        ExperimentSpec("E2", "amplitude", True, "sobi"),
        ExperimentSpec("E3", "amplitude_phase", True, "sobi"),
        ExperimentSpec("E4", "amplitude", True, "iva_g"),
        ExperimentSpec("E5", "amplitude_phase", True, "iva_g", primary=True),
        ExperimentSpec("E6", "rx_ratio", True, "iva_g"),
        ExperimentSpec("B_FASTICA", "amplitude", True, "fastica"),
    )


def unwrap_mat_object(value: object) -> np.ndarray:
    current = value
    while isinstance(current, np.ndarray) and current.dtype == object:
        current = current[0]
    return np.asarray(current)


def load_complex_dataset(data_dir: Path, label: str) -> ComplexDataset:
    matches = sorted(data_dir.glob(f"**/{label}.mat"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one MAT for {label}; found {len(matches)}")
    trace = sio.loadmat(matches[0])["trace"].flatten()
    csi = np.asarray([unwrap_mat_object(packet["csi"]) for packet in trace])
    timestamps = np.asarray(
        [float(unwrap_mat_object(packet["timestamp_low"]).squeeze()) for packet in trace], dtype=float
    )
    if csi.shape[1:] != (3, 3, 30) or not np.iscomplexobj(csi):
        raise ValueError(f"Expected complex CSI shaped samples x 3 x 3 x 30; got {csi.shape}")
    if not np.all(np.isfinite(csi)):
        raise ValueError("CSI contains non-finite samples")
    duration_s = float((timestamps[-1] - timestamps[0]) / 1_000_000.0)
    fs_hz = float((len(timestamps) - 1) / duration_s)
    return ComplexDataset(label, matches[0], csi, timestamps, fs_hz, duration_s)


def extract_feature_views(csi: np.ndarray, representation: str) -> list[FeatureView]:
    """Create nine label-blind real-valued views from structured complex CSI."""
    if csi.ndim != 4 or csi.shape[1:] != (3, 3, 30):
        raise ValueError("CSI must have shape samples x 3 Tx x 3 Rx x 30 subcarriers")
    views: list[FeatureView] = []
    eps = np.finfo(float).eps
    if representation in {"amplitude", "amplitude_phase"}:
        for tx in range(3):
            for rx in range(3):
                link = csi[:, tx, rx, :]
                columns: list[np.ndarray] = []
                names: list[str] = []
                groups: list[int] = []
                phase_increment = np.angle(link[:, 1:] * np.conj(link[:, :-1]))
                for subcarrier in range(30):
                    columns.append(np.abs(link[:, subcarrier]))
                    names.append(f"amplitude_sc_{subcarrier:02d}")
                    groups.append(subcarrier)
                    if representation == "amplitude_phase" and subcarrier > 0:
                        angle = phase_increment[:, subcarrier - 1]
                        columns.extend((np.sin(angle), np.cos(angle)))
                        names.extend((f"phase_sin_dsc_{subcarrier:02d}", f"phase_cos_dsc_{subcarrier:02d}"))
                        groups.extend((subcarrier, subcarrier))
                views.append(
                    FeatureView(
                        name=f"tx{tx + 1}_rx{rx + 1}",
                        representation=representation,
                        data=np.column_stack(columns),
                        group_ids=np.asarray(groups, dtype=int),
                        feature_names=tuple(names),
                    )
                )
        return views
    if representation in {"rx_ratio", "rx_ratio_motion"}:
        for tx in range(3):
            for pair_index, (left, right) in enumerate(((0, 1), (0, 2), (1, 2)), start=1):
                left_csi = csi[:, tx, left, :]
                right_csi = csi[:, tx, right, :]
                conjugate_ratio = left_csi * np.conj(right_csi)
                log_ratio = np.log(np.abs(left_csi) + eps) - np.log(np.abs(right_csi) + eps)
                angle = np.angle(conjugate_ratio)
                if representation == "rx_ratio_motion":
                    log_ratio = np.diff(log_ratio, axis=0, prepend=log_ratio[[0]])
                    angle = np.angle(
                        conjugate_ratio
                        * np.conj(np.vstack((conjugate_ratio[[0]], conjugate_ratio[:-1])))
                    )
                columns, names, groups = [], [], []
                for subcarrier in range(30):
                    columns.extend((log_ratio[:, subcarrier], np.sin(angle[:, subcarrier]), np.cos(angle[:, subcarrier])))
                    names.extend(
                        (
                            f"{'dtime_' if representation == 'rx_ratio_motion' else ''}log_amplitude_ratio_sc_{subcarrier:02d}",
                            f"phase_ratio_{'change_' if representation == 'rx_ratio_motion' else ''}sin_sc_{subcarrier:02d}",
                            f"phase_ratio_{'change_' if representation == 'rx_ratio_motion' else ''}cos_sc_{subcarrier:02d}",
                        )
                    )
                    groups.extend((subcarrier, subcarrier, subcarrier))
                views.append(
                    FeatureView(
                        name=f"tx{tx + 1}_rxpair_{pair_index}",
                        representation=representation,
                        data=np.column_stack(columns),
                        group_ids=np.asarray(groups, dtype=int),
                        feature_names=tuple(names),
                    )
                )
        return views
    raise ValueError(f"Unknown representation: {representation}")


def _robust_zscore(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    scale = 1.4826 * mad
    if scale < 1e-12:
        scale = float(np.std(values))
    if scale < 1e-12:
        return np.zeros_like(values)
    return (values - median) / scale


def reflected_sos_filter(
    data: np.ndarray,
    fs_hz: float,
    low_hz: float | None,
    high_hz: float,
    order: int = 4,
    pad_ms: int = EDGE_MARGIN_MS,
) -> np.ndarray:
    values = np.asarray(data, dtype=float)
    if high_hz >= fs_hz / 2:
        high_hz = 0.95 * fs_hz / 2
    kind = "bandpass" if low_hz is not None and low_hz > 0 else "lowpass"
    cutoff: float | tuple[float, float] = (low_hz, high_hz) if kind == "bandpass" else high_hz
    sos = butter(order, cutoff, btype=kind, fs=fs_hz, output="sos")
    pad = min(max(1, int(round(fs_hz * pad_ms / 1000.0))), len(values) - 2)
    padded = np.pad(values, ((pad, pad), (0, 0)), mode="reflect") if values.ndim == 2 else np.pad(values, (pad, pad), mode="reflect")
    filtered = sosfiltfilt(sos, padded, axis=0, padtype=None)
    return filtered[pad:-pad]


def quality_select_view(
    view: FeatureView,
    fs_hz: float,
    keep_fraction: float = 0.5,
    minimum_groups: int = 15,
) -> tuple[FeatureView, list[dict[str, Any]]]:
    data = np.asarray(view.data, dtype=float)
    low = np.percentile(data, 1, axis=0)
    high = np.percentile(data, 99, axis=0)
    outliers = (data < low) | (data > high)
    normalized = StandardScaler().fit_transform(np.clip(data, low, high))
    motion = reflected_sos_filter(normalized, fs_hz, 0.5, 10.0)
    residual = reflected_sos_filter(normalized, fs_hz, 10.0, min(100.0, 0.45 * fs_hz))
    groups = sorted(np.unique(view.group_ids).tolist())
    aggregate = np.column_stack(
        [np.mean(normalized[:, view.group_ids == group], axis=1) for group in groups]
    )
    correlation = np.abs(np.corrcoef(aggregate, rowvar=False))
    np.fill_diagonal(correlation, np.nan)
    snr_values, coherence_values, outlier_values = [], [], []
    for group_index, group in enumerate(groups):
        columns = view.group_ids == group
        motion_variance = float(np.mean(np.var(motion[:, columns], axis=0)))
        residual_variance = float(np.mean(np.var(residual[:, columns], axis=0)))
        snr_values.append(math.log((motion_variance + 1e-12) / (residual_variance + 1e-12)))
        coherence_values.append(float(np.nanmedian(correlation[group_index])))
        outlier_values.append(float(np.mean(outliers[:, columns])))
    score = (
        0.5 * _robust_zscore(np.asarray(snr_values))
        + 0.3 * _robust_zscore(np.asarray(coherence_values))
        - 0.2 * _robust_zscore(np.asarray(outlier_values))
    )
    keep_count = min(len(groups), max(minimum_groups, int(math.ceil(len(groups) * keep_fraction))))
    order = np.lexsort((np.asarray(groups), -score))
    selected_groups = set(np.asarray(groups)[order[:keep_count]].tolist())
    selected_columns = np.asarray([group in selected_groups for group in view.group_ids], dtype=bool)
    selected = FeatureView(
        name=view.name,
        representation=view.representation,
        data=view.data[:, selected_columns],
        group_ids=view.group_ids[selected_columns],
        feature_names=tuple(np.asarray(view.feature_names, dtype=object)[selected_columns].tolist()),
    )
    rows = [
        {
            "representation": view.representation,
            "view": view.name,
            "group_id": group,
            "motion_snr_log": snr_values[index],
            "coherence": coherence_values[index],
            "outlier_fraction": outlier_values[index],
            "quality_score": float(score[index]),
            "selected": group in selected_groups,
        }
        for index, group in enumerate(groups)
    ]
    return selected, rows


def preprocess_feature_view(view: FeatureView, fs_hz: float) -> np.ndarray:
    data = np.asarray(view.data, dtype=float)
    low = np.percentile(data, 1, axis=0, keepdims=True)
    high = np.percentile(data, 99, axis=0, keepdims=True)
    normalized = StandardScaler().fit_transform(np.clip(data, low, high))
    return reflected_sos_filter(normalized, fs_hz, None, 10.0)


def whiten_views(
    views: Sequence[np.ndarray], n_components: int = N_COMPONENTS
) -> tuple[list[np.ndarray], list[PCA]]:
    if n_components <= 0:
        raise ValueError("n_components must be positive")
    whitened, models = [], []
    for view in views:
        model = PCA(n_components=n_components, whiten=True, svd_solver="full")
        transformed = standardize_components(model.fit_transform(view))
        whitened.append(transformed)
        models.append(model)
    return whitened, models


def _medoid_component(signals: np.ndarray) -> tuple[np.ndarray, float, int]:
    standardized = standardize_components(signals)
    similarity = np.abs(np.corrcoef(standardized, rowvar=False))
    medoid = int(np.argmax(np.mean(similarity, axis=1)))
    peers = np.delete(similarity[medoid], medoid)
    return standardized[:, medoid], float(np.median(peers)) if len(peers) else 1.0, medoid


def _represent_view_sources(
    view_sources: Sequence[np.ndarray], n_components: int = N_COMPONENTS
) -> tuple[np.ndarray, np.ndarray, float]:
    reference = view_sources[0]
    aligned = [standardize_components(reference)]
    for candidate in view_sources[1:]:
        aligned.append(align_components(reference, candidate)[0])
    stacked = np.stack(aligned, axis=2)  # time x components x views
    representatives, correlations = [], []
    for component in range(n_components):
        medoid, correlation, _ = _medoid_component(stacked[:, component, :])
        representatives.append(medoid)
        correlations.append(correlation)
    return np.column_stack(representatives), stacked, float(np.median(correlations))


def separate_sobi_views(
    views: Sequence[np.ndarray], fs_hz: float, n_components: int = N_COMPONENTS
) -> SeparationResult:
    whitened, models = whiten_views(views, n_components)
    lags = lag_samples(fs_hz, (25, 50, 100, 200, 400))
    sources, errors = [], []
    for data, white, model in zip(views, whitened, models):
        separated, rotation = sobi(white, lags)
        sources.append(separated)
        reconstructed = model.inverse_transform(separated @ rotation.T)
        errors.append(relative_reconstruction_error(data, reconstructed))
    components, view_components, median_corr = _represent_view_sources(sources, n_components)
    return SeparationResult(
        components=components,
        view_components=view_components,
        convergence={"converged": True, "runs": 1, "lags_samples": list(lags)},
        reconstruction_error=float(np.mean(errors)),
        median_view_correlation=median_corr,
    )


def separate_fastica_views(
    views: Sequence[np.ndarray], seed: int = 0, n_components: int = N_COMPONENTS
) -> SeparationResult:
    whitened, models = whiten_views(views, n_components)
    sources, errors, iterations = [], [], []
    for data, white, model in zip(views, whitened, models):
        separator = FastICA(
            whiten=False,
            random_state=seed,
            max_iter=2000,
            tol=1e-4,
            fun="logcosh",
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            raw_separated = separator.fit_transform(white)
        separated = standardize_components(raw_separated)
        sources.append(separated)
        errors.append(
            relative_reconstruction_error(data, model.inverse_transform(separator.inverse_transform(raw_separated)))
        )
        iterations.append(int(separator.n_iter_))
    components, view_components, median_corr = _represent_view_sources(sources, n_components)
    return SeparationResult(
        components=components,
        view_components=view_components,
        convergence={
            "converged": all(value < 2000 for value in iterations),
            "runs": 1,
            "iterations": max(iterations),
            "warnings": sorted({str(item.message) for item in caught}),
        },
        reconstruction_error=float(np.mean(errors)),
        median_view_correlation=median_corr,
    )


def separate_iva_views(
    views: Sequence[np.ndarray],
    iva_runs: int = DEFAULT_IVA_RUNS,
    seed: int = 20260721,
    max_iter: int = 1024,
    variant: str = "iva_g",
    n_components: int = N_COMPONENTS,
) -> SeparationResult:
    try:
        from independent_vector_analysis import consistent_iva
    except ImportError as exc:  # pragma: no cover - environment error
        raise RuntimeError("Install independent-vector-analysis==0.3.6 to run IVA") from exc
    normalized_variant = variant.lower().replace("-", "_")
    if normalized_variant not in {"iva_g", "iva_l_sos"}:
        raise ValueError("variant must be 'iva_g' or 'iva_l_sos'")
    whitened, _ = whiten_views(views, n_components)
    x = np.stack([view.T for view in whitened], axis=2)
    state = np.random.get_state()
    np.random.seed(seed)
    iva_kwargs: dict[str, Any] = {
        "whiten": False,
        "jdiag_initW": False,
        "max_iter": max_iter,
        "W_diff_stop": 1e-6,
        "verbose": False,
    }
    if normalized_variant == "iva_g":
        iva_kwargs["opt_approach"] = "newton"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with contextlib.redirect_stderr(io.StringIO()):
                result = consistent_iva(
                    x,
                    which_iva=normalized_variant,
                    n_runs=iva_runs,
                    parallel=False,
                    **iva_kwargs,
                )
    finally:
        np.random.set_state(state)
    sources = np.asarray(result["S"])  # components x time x views
    representatives, correlations = [], []
    for component in range(n_components):
        medoid, correlation, _ = _medoid_component(sources[component])
        representatives.append(medoid)
        correlations.append(correlation)
    view_components = np.moveaxis(sources, (0, 1, 2), (1, 0, 2))
    w_change = np.asarray(result.get("W_change", []), dtype=float)
    cross_isi = np.asarray(result.get("cross_isi", []), dtype=float)
    finite_cross_isi = cross_isi[np.isfinite(cross_isi)]
    seed_consensus = (
        float(1.0 - np.clip(np.median(finite_cross_isi), 0.0, 1.0))
        if finite_cross_isi.size
        else math.nan
    )
    convergence = {
        "converged": bool(len(w_change) and w_change[-1] < 1e-6),
        "runs": iva_runs,
        "iterations": int(len(w_change)),
        "final_w_change": float(w_change[-1]) if len(w_change) else math.nan,
        "selected_cost": float(np.min(result["cost"])) if len(result.get("cost", [])) else math.nan,
        "variant": normalized_variant,
        "median_cross_isi": float(np.median(finite_cross_isi)) if finite_cross_isi.size else math.nan,
        "seed_consensus_correlation": seed_consensus,
    }
    return SeparationResult(
        components=np.column_stack(representatives),
        view_components=view_components,
        convergence=convergence,
        reconstruction_error=None,
        median_view_correlation=float(np.median(correlations)),
    )


def leave_one_view_out_stability(
    views: Sequence[np.ndarray],
    reference: np.ndarray,
    iva_runs: int,
    threshold: float = 0.80,
) -> dict[str, Any]:
    n_components = reference.shape[1]
    correlations = np.zeros((len(views), n_components), dtype=float)
    for omitted in range(len(views)):
        subset = [view for index, view in enumerate(views) if index != omitted]
        result = separate_iva_views(
            subset, iva_runs=iva_runs, seed=20260721 + omitted, n_components=n_components
        )
        aligned, _, _ = align_components(reference, result.components)
        correlations[omitted] = np.diag(
            np.corrcoef(standardize_components(reference).T, aligned.T)[:n_components, n_components:]
        )
    absolute = np.abs(correlations)
    return {
        "median_correlation": float(np.median(absolute)),
        "accepted_omissions": int(np.sum(np.median(absolute, axis=1) >= threshold)),
        "required_omissions": 7,
        "per_omission": absolute.tolist(),
    }


def valid_sample_mask(times: np.ndarray, edge_margin_ms: int = EDGE_MARGIN_MS) -> np.ndarray:
    margin = edge_margin_ms / 1000.0
    return (times >= times[0] + margin) & (times <= times[-1] - margin)


def corrected_motion_envelope(component: np.ndarray, fs_hz: float, window_ms: int = 100) -> np.ndarray:
    signal = standardize_components(np.asarray(component))[:, 0]
    window = max(1, int(round(fs_hz * window_ms / 1000.0)))
    envelope = uniform_filter1d(signal**2, size=window, mode="reflect")
    return (envelope - envelope.min()) / (np.ptp(envelope) + 1e-12)


def legacy_motion_envelope(component: np.ndarray, fs_hz: float, window_ms: int = 100) -> np.ndarray:
    signal = standardize_components(np.asarray(component))[:, 0]
    window = max(1, int(round(fs_hz * window_ms / 1000.0)))
    envelope = np.convolve(signal**2, np.ones(window) / window, mode="same")
    return (envelope - envelope.min()) / (np.ptp(envelope) + 1e-12)


def _activity_mask(times: np.ndarray, timeline: pd.DataFrame, activity: str) -> np.ndarray:
    mask = np.zeros(len(times), dtype=bool)
    for row in timeline.loc[timeline["activity"] == activity].itertuples():
        mask |= (times >= float(row.start_s)) & (times <= float(row.end_s))
    return mask


def continuous_activity_score(envelope: np.ndarray, fs_hz: float, activity: str, valid: np.ndarray) -> float:
    values = envelope[valid]
    frequencies, power = periodogram(values, fs=fs_hz)
    positive = frequencies > 0
    if activity == "walk":
        band = (frequencies >= 0.5) & (frequencies <= 3.0)
    elif activity == "rotation":
        band = (frequencies >= 0.1) & (frequencies <= 1.5)
    else:
        band = (frequencies >= 0.1) & (frequencies <= 10.0)
    return float(np.sum(power[band]) / (np.sum(power[positive]) + 1e-12))


def activity_metrics(
    envelope: np.ndarray,
    times: np.ndarray,
    timeline: pd.DataFrame,
    fs_hz: float,
    activity: str,
    edge_margin_ms: int = EDGE_MARGIN_MS,
) -> dict[str, Any]:
    valid = valid_sample_mask(times, edge_margin_ms)
    mask = _activity_mask(times, timeline, activity) & valid
    coverage = float(np.mean(mask[valid])) if valid.any() else math.nan
    if mask.any() and (valid & ~mask).any():
        auc = float(roc_auc_score(mask[valid].astype(int), envelope[valid]))
        ap = float(average_precision_score(mask[valid].astype(int), envelope[valid]))
    else:
        auc = ap = math.nan
    periodicity = continuous_activity_score(envelope, fs_hz, activity, valid)
    onset_error = predicted_onset = math.nan
    if activity == "stand_up":
        row = timeline.loc[timeline["activity"] == activity].sort_values("start_s").iloc[0]
        ground_truth = float(row["start_s"])
        derivative = np.gradient(envelope)
        valid_indices = np.flatnonzero(valid)
        predicted_index = int(valid_indices[np.argmax(derivative[valid])])
        predicted_onset = float(times[predicted_index])
        onset_error = abs(predicted_onset - ground_truth)
        score = 0.7 * math.exp(-onset_error / 0.25) + 0.3 * float(np.mean(envelope[mask]))
    else:
        score = periodicity
    return {
        "activity": activity,
        "interval_coverage": coverage,
        "roc_auc": auc,
        "average_precision": ap,
        "ap_prevalence_baseline": coverage,
        "periodicity": periodicity,
        "predicted_onset_s": predicted_onset,
        "onset_error_s": onset_error,
        "score": float(score),
    }


def assign_components(
    components: np.ndarray,
    times: np.ndarray,
    timeline: pd.DataFrame,
    fs_hz: float,
    legacy: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[np.ndarray]]:
    activities = tuple(sorted(set(timeline["activity"]) - {"stationary"}))
    envelope_fn = legacy_motion_envelope if legacy else corrected_motion_envelope
    envelopes = [envelope_fn(components[:, index], fs_hz) for index in range(components.shape[1])]
    metric_rows, matrix = [], np.zeros((len(envelopes), len(activities)), dtype=float)
    for component, envelope in enumerate(envelopes):
        for activity_index, activity in enumerate(activities):
            row = activity_metrics(envelope, times, timeline, fs_hz, activity, 0 if legacy else EDGE_MARGIN_MS)
            row["component_index"] = component
            metric_rows.append(row)
            matrix[component, activity_index] = row["score"]
    rows, columns = linear_sum_assignment(-matrix)
    assignments = [
        {"component_index": int(row), "activity": activities[int(column)], "score": float(matrix[row, column])}
        for row, column in zip(rows, columns)
    ]
    assigned = {row["component_index"] for row in assignments}
    assignments.extend(
        {"component_index": component, "activity": "background_or_nuisance", "score": math.nan}
        for component in range(len(envelopes))
        if component not in assigned
    )
    return assignments, metric_rows, envelopes


def stand_event_pvalue(
    envelopes: Sequence[np.ndarray],
    times: np.ndarray,
    timeline: pd.DataFrame,
    fs_hz: float,
    permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = 20260721,
) -> float:
    if not (timeline["activity"] == "stand_up").any():
        return math.nan
    observed = max(activity_metrics(env, times, timeline, fs_hz, "stand_up")["score"] for env in envelopes)
    valid = valid_sample_mask(times)
    indices = np.flatnonzero(valid)
    rng = np.random.default_rng(seed)
    null_scores = []
    for _ in range(permutations):
        shift = int(rng.integers(1, len(indices)))
        shifted_envelopes = []
        for envelope in envelopes:
            shifted = envelope.copy()
            shifted[indices] = np.roll(envelope[indices], shift)
            shifted_envelopes.append(shifted)
        null_scores.append(
            max(activity_metrics(env, times, timeline, fs_hz, "stand_up")["score"] for env in shifted_envelopes)
        )
    return float((1 + np.sum(np.asarray(null_scores) >= observed)) / (permutations + 1))


def _prepare_views(
    dataset: ComplexDataset,
    representation: str,
    quality_selection: bool,
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    views = extract_feature_views(dataset.csi, representation)
    quality_rows: list[dict[str, Any]] = []
    if quality_selection:
        selected = []
        for view in views:
            chosen, rows = quality_select_view(view, dataset.fs_hz)
            selected.append(chosen)
            quality_rows.extend(rows)
        views = selected
    return [preprocess_feature_view(view, dataset.fs_hz) for view in views], quality_rows


def run_recording(
    dataset: ComplexDataset,
    timeline: pd.DataFrame,
    output_dir: Path,
    iva_runs: int,
    permutations: int,
    run_leave_one_out: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    times = np.arange(len(dataset.csi), dtype=float) / dataset.fs_hz
    summary_rows, all_metric_rows, assignment_rows, quality_rows = [], [], [], []
    signal_columns: dict[str, np.ndarray] = {"time_s": times}
    raw_view_components: dict[str, np.ndarray] = {}
    prepared_cache: dict[tuple[str, bool], list[np.ndarray]] = {}
    primary_loo: dict[str, Any] | None = None
    for spec in experiment_matrix():
        key = (spec.representation, spec.quality_selection)
        if key not in prepared_cache:
            prepared_cache[key], rows = _prepare_views(dataset, *key)
            for row in rows:
                row["experiment_id"] = spec.experiment_id
            quality_rows.extend(rows)
        views = prepared_cache[key]
        if spec.separator == "sobi":
            separated = separate_sobi_views(views, dataset.fs_hz)
        elif spec.separator == "iva_g":
            separated = separate_iva_views(views, iva_runs=iva_runs)
        else:
            separated = separate_fastica_views(views)
        raw_view_components[spec.experiment_id] = separated.view_components
        assignments, metric_rows, envelopes = assign_components(
            separated.components, times, timeline, dataset.fs_hz, legacy=spec.legacy_evaluation
        )
        pvalue = stand_event_pvalue(envelopes, times, timeline, dataset.fs_hz, permutations)
        if spec.primary and run_leave_one_out:
            primary_loo = leave_one_view_out_stability(views, separated.components, iva_runs)
        for component in range(N_COMPONENTS):
            signal_columns[f"{spec.experiment_id}_component_{component + 1}"] = separated.components[:, component]
            signal_columns[f"{spec.experiment_id}_envelope_{component + 1}"] = envelopes[component]
        for row in assignments:
            assignment_rows.append({"recording": dataset.label, "experiment_id": spec.experiment_id, **row})
        for row in metric_rows:
            all_metric_rows.append({"recording": dataset.label, "experiment_id": spec.experiment_id, **row})
        summary_rows.append(
            {
                "recording": dataset.label,
                "experiment_id": spec.experiment_id,
                "representation": spec.representation,
                "quality_selection": spec.quality_selection,
                "separator": spec.separator,
                "primary": spec.primary,
                "median_view_correlation": separated.median_view_correlation,
                "reconstruction_error": separated.reconstruction_error,
                "stand_event_p_value": pvalue,
                "converged": separated.convergence.get("converged"),
                "iterations": separated.convergence.get("iterations", 0),
                "final_w_change": separated.convergence.get("final_w_change", math.nan),
                "median_cross_isi": separated.convergence.get("median_cross_isi", math.nan),
                "lagged_dependence": lagged_dependence(
                    separated.components, lag_samples(dataset.fs_hz, (25, 50, 100, 200, 400))
                ),
            }
        )
    write_csv(output_dir / "experiment_summary.csv", summary_rows)
    write_csv(output_dir / "activity_metrics.csv", all_metric_rows)
    write_csv(output_dir / "activity_assignments.csv", assignment_rows)
    write_csv(output_dir / "feature_quality.csv", quality_rows)
    pd.DataFrame(signal_columns).to_csv(output_dir / "components_and_envelopes.csv", index=False)
    np.savez_compressed(output_dir / "raw_view_components.npz", **raw_view_components)
    plot_recording_overlay(output_dir / "enhanced_temporal_overlay.png", times, timeline, signal_columns)
    plot_phase_diagnostics(output_dir / "phase_diagnostics.png", times, dataset.csi)
    details = {"leave_one_view_out": primary_loo}
    (output_dir / "recording_details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    return summary_rows, all_metric_rows, details


def run_enhanced_pilot(
    recordings: Sequence[tuple[str, Path, str]],
    output_dir: Path,
    repo_root: Path,
    iva_runs: int = DEFAULT_IVA_RUNS,
    permutations: int = DEFAULT_PERMUTATIONS,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    all_summaries, all_metrics, recording_details = [], [], {}
    synchronization_rows = []
    for label, timeline_path, role in recordings:
        dataset = load_complex_dataset(repo_root / "data", label)
        timeline = load_timeline(timeline_path, label, dataset.duration_s)
        video_matches = sorted((repo_root / "data").glob(f"**/{label}.mp4"))
        if len(video_matches) != 1:
            raise FileNotFoundError(f"Expected exactly one MP4 for {label}; found {len(video_matches)}")
        video_duration = mp4_duration_seconds(video_matches[0])
        synchronization_rows.append(
            {
                "recording": label,
                "role": role,
                "csi_duration_s": dataset.duration_s,
                "video_duration_s": video_duration,
                "difference_s": video_duration - dataset.duration_s,
                "global_offset_s": 0.0,
            }
        )
        summaries, metrics, details = run_recording(
            dataset,
            timeline,
            output_dir / label,
            iva_runs,
            permutations,
            run_leave_one_out=role == "validation",
        )
        for row in summaries:
            row["role"] = role
        all_summaries.extend(summaries)
        all_metrics.extend(metrics)
        recording_details[label] = details
    summary_path = output_dir / "cross_recording_summary.csv"
    metrics_path = output_dir / "cross_recording_activity_metrics.csv"
    sync_path = output_dir / "synchronization.csv"
    write_csv(summary_path, all_summaries)
    write_csv(metrics_path, all_metrics)
    write_csv(sync_path, synchronization_rows)
    decision = evaluate_validation_gate(all_summaries, all_metrics, recording_details)
    paths = {
        "summary": summary_path,
        "metrics": metrics_path,
        "synchronization": sync_path,
        "report": output_dir / "enhanced_pilot_report.md",
        "pdf_report": output_dir / "enhanced_pilot_report.pdf",
        "manifest": output_dir / "enhanced_pilot_manifest.json",
        **{f"{label}_outputs": output_dir / label for label, _, _ in recordings},
    }
    report = render_enhanced_report(all_summaries, all_metrics, synchronization_rows, decision, recordings)
    paths["report"].write_text(report, encoding="utf-8")
    render_pdf(paths["pdf_report"], report)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "recordings": [
            {"label": label, "timeline": str(timeline), "role": role} for label, timeline, role in recordings
        ],
        "experiment_matrix": [asdict(spec) for spec in experiment_matrix()],
        "fixed_parameters": {
            "edge_margin_ms": EDGE_MARGIN_MS,
            "quality_formula": "0.5*z(motion_snr_log)+0.3*z(coherence)-0.2*z(outlier_fraction)",
            "quality_keep_fraction": 0.5,
            "quality_minimum_groups": 15,
            "iva_runs": iva_runs,
            "iva_algorithm": "IVA-G newton, 1024 max iterations, W_diff_stop=1e-6",
            "permutations": permutations,
            "components": N_COMPONENTS,
        },
        "label_use": (
            "The experiment matrix is fixed in code; representation, quality selection, and separation functions "
            "do not receive timeline data."
        ),
        "dependencies": {
            "independent-vector-analysis": "0.3.6",
            "imageio": ">=2.37,<3",
            "imageio-ffmpeg": "0.6.0",
        },
        "timeline_review": "Timestamped contact sheets sampled at 20 FPS; boundary uncertainty approximately one frame.",
        "continuous_activity_limitation": (
            "Walk and rotation span their full videos; interval ROC-AUC/AP are unavailable and not imputed."
        ),
        "decision_gate": decision,
        "outputs": {name: str(path) for name, path in paths.items()},
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return paths


def evaluate_validation_gate(
    summaries: Sequence[dict[str, Any]],
    metrics: Sequence[dict[str, Any]],
    details: dict[str, Any],
) -> dict[str, Any]:
    validation = next((row["recording"] for row in summaries if row.get("role") == "validation"), None)
    if validation is None:
        return {"proceed": False, "conditions": {"validation_recording_present": False}}
    primary = next(row for row in summaries if row["recording"] == validation and row["experiment_id"] == "E5")
    baseline = next(row for row in summaries if row["recording"] == validation and row["experiment_id"] == "E1")
    fastica = next(
        row for row in summaries if row["recording"] == validation and row["experiment_id"] == "B_FASTICA"
    )
    loo = details.get(validation, {}).get("leave_one_view_out") or {}
    primary_stand = [
        row for row in metrics
        if row["recording"] == validation and row["experiment_id"] == "E5" and row["activity"] == "stand_up"
    ]
    baseline_stand = [
        row for row in metrics
        if row["recording"] == validation and row["experiment_id"] == "E1" and row["activity"] == "stand_up"
    ]
    primary_walk = [
        row for row in metrics
        if row["recording"] == validation and row["experiment_id"] == "E5" and row["activity"] == "walk"
    ]
    baseline_walk = [
        row for row in metrics
        if row["recording"] == validation and row["experiment_id"] == "E1" and row["activity"] == "walk"
    ]
    conditions = {
        "stand_event_p_below_0_05": finite(primary["stand_event_p_value"], 1.0) < 0.05,
        "median_view_correlation_at_least_0_80": finite(primary["median_view_correlation"], 0.0) >= 0.80,
        "leave_one_view_out_at_least_7_of_9": int(loo.get("accepted_omissions", 0)) >= 7,
        "stand_onset_better_than_corrected_sobi": min_metric(primary_stand, "onset_error_s") < min_metric(
            baseline_stand, "onset_error_s"
        ),
        "walking_periodicity_better_than_corrected_sobi": max_metric(primary_walk, "periodicity") > max_metric(
            baseline_walk, "periodicity"
        ),
        "lagged_dependence_below_sobi_and_fastica": finite(primary["lagged_dependence"], math.inf)
        < min(finite(baseline["lagged_dependence"], -math.inf), finite(fastica["lagged_dependence"], -math.inf)),
    }
    return {"proceed": all(conditions.values()), "validation_recording": validation, "conditions": conditions}


def plot_recording_overlay(
    path: Path,
    times: np.ndarray,
    timeline: pd.DataFrame,
    signals: dict[str, np.ndarray],
) -> None:
    import matplotlib.pyplot as plt

    experiments = ("E1", "E3", "E5", "E6")
    fig, axes = plt.subplots(len(experiments), 1, figsize=(12, 10), sharex=True)
    colors = {"stand_up": "#ef8a62", "walk": "#67a9cf", "rotation": "#9970ab"}
    for axis, experiment in zip(axes, experiments):
        for activity, color in colors.items():
            for row in timeline.loc[timeline["activity"] == activity].itertuples():
                axis.axvspan(row.start_s, row.end_s, color=color, alpha=0.10)
        for component in range(1, N_COMPONENTS + 1):
            key = f"{experiment}_envelope_{component}"
            axis.plot(times, signals[key] + 1.15 * (component - 1), label=f"component {component}")
        axis.set_title(experiment)
        axis.grid(alpha=0.2)
        axis.legend(loc="upper right", ncol=3, fontsize=8)
    axes[-1].set_xlabel("seconds from recording start")
    fig.suptitle("Enhanced activity-related component envelopes")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_phase_diagnostics(path: Path, times: np.ndarray, csi: np.ndarray) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    for index, (tx, rx) in enumerate(((0, 0), (1, 1), (2, 2))):
        link = csi[:, tx, rx]
        raw = np.angle(link[:, 0])
        invariant = np.angle(link[:, 1] * np.conj(link[:, 0]))
        axes[index].plot(times, raw, alpha=0.45, linewidth=0.7, label="raw phase sc0")
        axes[index].plot(times, invariant, alpha=0.8, linewidth=0.7, label="adjacent conjugate phase")
        axes[index].set_ylabel(f"tx{tx + 1}/rx{rx + 1}")
        axes[index].grid(alpha=0.2)
        axes[index].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("seconds from recording start")
    fig.suptitle("Raw and packet-common-phase-invariant diagnostics")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def render_enhanced_report(
    summaries: Sequence[dict[str, Any]],
    metrics: Sequence[dict[str, Any]],
    synchronization: Sequence[dict[str, Any]],
    decision: dict[str, Any],
    recordings: Sequence[tuple[str, Path, str]],
) -> str:
    assignments_note = (
        "Walking and rotation occupy the complete valid duration in their videos. Their interval ROC-AUC and "
        "average precision are therefore reported as unavailable; periodicity is used for automatic assignment."
    )
    return f"""# Enhanced multi-view CSI activity-separation study

## Result

Validation gate: **{'PASS' if decision['proceed'] else 'FAIL'}**.

{assignments_note}

## Recordings and synchronization

{markdown_table(synchronization)}

## Fixed ablation matrix

{markdown_table([asdict(spec) for spec in experiment_matrix()])}

## Separation summary

{markdown_table(summaries)}

## Validation conditions

{markdown_table([{'condition': key, 'passed': value} for key, value in decision['conditions'].items()])}

## Interpretation constraints

- `act_10_9` is exploratory, `act_100_36` is the unchanged same-activity validation recording, and `act_100_10` is a changed-activity stress test.
- Feature quality, phase representations, and IVA-G settings are label-blind and fixed before scoring.
- Stable components are motion-related estimates, not verified physical-user identities.
- The stationary participant is a physical background control, not a time interval where all other motion stops.
- No repeated or stretched data is counted as additional evidence.
"""


def render_pdf(path: Path, report: str) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    fixed = datetime(2000, 1, 1, tzinfo=timezone.utc)
    with PdfPages(path, metadata={"Title": "Enhanced CSI pilot", "CreationDate": fixed, "ModDate": fixed}) as pdf:
        lines = report.splitlines()
        for start in range(0, len(lines), 45):
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(0.05, 0.96, "\n".join(lines[start : start + 45]), va="top", family="monospace", fontsize=7)
            pdf.savefig(fig)
            plt.close(fig)


def min_metric(rows: Sequence[dict[str, Any]], key: str) -> float:
    values = [finite(row.get(key), math.inf) for row in rows]
    return min(values, default=math.inf)


def max_metric(rows: Sequence[dict[str, Any]], key: str) -> float:
    values = [finite(row.get(key), -math.inf) for row in rows]
    return max(values, default=-math.inf)


def finite(value: Any, fallback: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return fallback
    return result if math.isfinite(result) else fallback


def markdown_table(rows: Sequence[dict[str, Any]]) -> str:
    if not rows:
        return "No rows available."
    columns = list(rows[0].keys())
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = [
        "| " + " | ".join(format_value(row.get(column)) for column in columns) + " |" for row in rows
    ]
    return "\n".join((header, separator, *body))


def format_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6f}" if math.isfinite(value) else "N/A"
    return str(value).replace("|", "\\|")


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
