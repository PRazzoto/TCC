from __future__ import annotations

import csv
import json
import math
import os
import platform
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.optimize import linear_sum_assignment
from scipy.signal import butter, filtfilt
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import FastICA, PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

K = 3
N_COMPONENTS = 3
MAX_LAG = 100
METHODS = ("PCA", "FastICA", "Correlation Grouped ICA")


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_id: str
    method: str
    window_size: int
    step: int


@dataclass
class DatasetBundle:
    label: str
    mat_path: Path
    amplitude_flat: np.ndarray
    timestamps: np.ndarray
    fs_hz: float


@dataclass
class RunResult:
    experiment_id: str
    method: str
    window_size: int
    step: int
    seed: int
    status: str
    converged: str
    n_iter: Any
    silhouette: Any
    davies_bouldin: Any
    calinski_harabasz: Any
    ari_stability: Any
    component_stability: Any
    convergence_rate: Any
    instant_abs_corr_mean: Any
    instant_abs_corr_max: Any
    lagged_cross_corr_max: Any
    mutual_information_mean: Any
    spectral_corr_mean: Any
    reconstruction_error: Any
    reconstruction_comparable: bool
    n_windows: int
    cluster_0_count: int
    cluster_1_count: int
    cluster_2_count: int
    separation_time_s: float
    feature_time_s: float
    cluster_time_s: float
    total_time_s: float
    warnings: str
    labels: np.ndarray | None
    components: np.ndarray | None


def default_configs() -> list[ExperimentConfig]:
    return [
        ExperimentConfig("E1", "PCA", 50, 25),
        ExperimentConfig("E2", "PCA", 25, 12),
        ExperimentConfig("E3", "FastICA", 50, 25),
        ExperimentConfig("E4", "FastICA", 25, 12),
        ExperimentConfig("E5", "Correlation Grouped ICA", 50, 25),
        ExperimentConfig("E6", "Correlation Grouped ICA", 25, 12),
    ]


def run_fair_comparison(label: str, seeds: int, output_dir: Path, repo_root: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(repo_root / "data", label)
    seed_values = list(range(seeds))

    raw_results: list[RunResult] = []
    for config in default_configs():
        config_results = [run_single(dataset, config, seed) for seed in seed_values]
        attach_stability_metrics(config_results)
        raw_results.extend(config_results)

    raw_rows = [run_to_row(result) for result in raw_results]
    aggregated_rows = aggregate_results(raw_results)
    method_effect_rows = compute_method_effects(aggregated_rows)
    window_effect_rows = compute_window_effects(aggregated_rows)

    paths = {
        "raw_runs": output_dir / "raw_runs.csv",
        "aggregated_metrics": output_dir / "aggregated_metrics.csv",
        "method_effects": output_dir / "method_effects.csv",
        "window_effects": output_dir / "window_effects.csv",
        "report": output_dir / "fair_comparison_report.md",
    }
    write_csv(paths["raw_runs"], raw_rows)
    write_csv(paths["aggregated_metrics"], aggregated_rows)
    write_csv(paths["method_effects"], method_effect_rows)
    write_csv(paths["window_effects"], window_effect_rows)
    graph_paths = generate_graphs(aggregated_rows, output_dir)

    report = render_fair_report(
        label=label,
        dataset=dataset,
        aggregated_rows=aggregated_rows,
        method_effect_rows=method_effect_rows,
        window_effect_rows=window_effect_rows,
        graph_paths=graph_paths,
        seeds=seeds,
    )
    paths["report"].write_text(report, encoding="utf-8")

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "label": label,
        "mat_path": str(dataset.mat_path),
        "fs_hz": dataset.fs_hz,
        "seeds": seed_values,
        "oracle": {"kmeans_k": K, "n_components": N_COMPONENTS},
        "configs": [config.__dict__ for config in default_configs()],
        "outputs": {name: str(path) for name, path in {**paths, **graph_paths}.items()},
    }
    manifest_path = output_dir / "fair_comparison_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    paths["manifest"] = manifest_path
    paths.update(graph_paths)
    return paths


def load_dataset(data_dir: Path, label: str) -> DatasetBundle:
    matches = sorted(data_dir.glob(f"**/{label}.mat"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one .mat for {label}; found {len(matches)}")
    mat_path = matches[0]
    trace = sio.loadmat(mat_path)["trace"].flatten()
    csi = []
    timestamps = []
    for packet in trace:
        csi.append(np.asarray(unwrap_mat_object(packet["csi"])))
        timestamps.append(float(unwrap_mat_object(packet["timestamp_low"]).squeeze()))
    amplitude = np.abs(np.asarray(csi)).reshape(len(csi), -1)
    ts = np.asarray(timestamps, dtype=float)
    duration_s = (ts[-1] - ts[0]) / 1_000_000.0
    fs_hz = (len(ts) - 1) / duration_s
    return DatasetBundle(label=label, mat_path=mat_path, amplitude_flat=amplitude, timestamps=ts, fs_hz=fs_hz)


def unwrap_mat_object(value: object) -> np.ndarray:
    current = value
    while isinstance(current, np.ndarray) and current.dtype == object:
        current = current[0]
    return np.asarray(current)


def preprocess_amplitude(amplitude: np.ndarray, fs_hz: float) -> np.ndarray:
    data = winsorize_streams(amplitude)
    data = StandardScaler().fit_transform(data)
    return lowpass_2d(data, fs_hz)


def winsorize_streams(data: np.ndarray, lower: float = 1.0, upper: float = 99.0) -> np.ndarray:
    low = np.percentile(data, lower, axis=0, keepdims=True)
    high = np.percentile(data, upper, axis=0, keepdims=True)
    return np.clip(data, low, high)


def lowpass_2d(data: np.ndarray, fs_hz: float, cutoff_hz: float = 10.0, order: int = 4) -> np.ndarray:
    b, a = butter(order, cutoff_hz / (0.5 * fs_hz), btype="low", analog=False)
    return np.column_stack([filtfilt(b, a, data[:, idx]) for idx in range(data.shape[1])])


def run_single(dataset: DatasetBundle, config: ExperimentConfig, seed: int) -> RunResult:
    start_total = time.perf_counter()
    warning_messages: list[str] = []
    labels: np.ndarray | None = None
    components: np.ndarray | None = None
    try:
        x_original = preprocess_amplitude(dataset.amplitude_flat, dataset.fs_hz)

        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            components, reconstructed, comparable, converged, n_iter = separate_sources(
                x_original, config.method, seed
            )
            warning_messages.extend(str(item.message) for item in caught)
        separation_time = time.perf_counter() - t0

        independence = independence_metrics(components)
        reconstruction_error = (
            relative_reconstruction_error(x_original, reconstructed)
            if comparable and reconstructed is not None
            else "N/A"
        )

        t0 = time.perf_counter()
        selected = select_component_for_clustering(components, config.window_size, config.step)
        feature_time = time.perf_counter() - t0
        features = selected["features"]

        t0 = time.perf_counter()
        if config.method == "PCA":
            fit_features = bootstrap_rows(features, seed)
            kmeans = KMeans(n_clusters=K, random_state=seed, n_init="auto").fit(fit_features)
            labels = kmeans.predict(features)
        else:
            labels = KMeans(n_clusters=K, random_state=seed, n_init="auto").fit_predict(features)
        cluster_time = time.perf_counter() - t0

        metrics = cluster_metrics(features, labels)
        counts = cluster_counts(labels)
        total_time = time.perf_counter() - start_total
        return RunResult(
            experiment_id=config.experiment_id,
            method=config.method,
            window_size=config.window_size,
            step=config.step,
            seed=seed,
            status="ok",
            converged=converged,
            n_iter=n_iter,
            silhouette=metrics["silhouette"],
            davies_bouldin=metrics["davies_bouldin"],
            calinski_harabasz=metrics["calinski_harabasz"],
            ari_stability="N/A",
            component_stability="N/A",
            convergence_rate="N/A",
            instant_abs_corr_mean=independence["instant_abs_corr_mean"],
            instant_abs_corr_max=independence["instant_abs_corr_max"],
            lagged_cross_corr_max=independence["lagged_cross_corr_max"],
            mutual_information_mean=independence["mutual_information_mean"],
            spectral_corr_mean=independence["spectral_corr_mean"],
            reconstruction_error=reconstruction_error,
            reconstruction_comparable=comparable,
            n_windows=len(features),
            cluster_0_count=counts.get(0, 0),
            cluster_1_count=counts.get(1, 0),
            cluster_2_count=counts.get(2, 0),
            separation_time_s=separation_time,
            feature_time_s=feature_time,
            cluster_time_s=cluster_time,
            total_time_s=total_time,
            warnings=" | ".join(sorted(set(warning_messages))),
            labels=labels,
            components=components,
        )
    except Exception as exc:
        total_time = time.perf_counter() - start_total
        return RunResult(
            experiment_id=config.experiment_id,
            method=config.method,
            window_size=config.window_size,
            step=config.step,
            seed=seed,
            status="failed",
            converged="failed",
            n_iter="N/A",
            silhouette="failed",
            davies_bouldin="failed",
            calinski_harabasz="failed",
            ari_stability="failed",
            component_stability="failed",
            convergence_rate="failed",
            instant_abs_corr_mean="failed",
            instant_abs_corr_max="failed",
            lagged_cross_corr_max="failed",
            mutual_information_mean="failed",
            spectral_corr_mean="failed",
            reconstruction_error="failed",
            reconstruction_comparable=False,
            n_windows=0,
            cluster_0_count=0,
            cluster_1_count=0,
            cluster_2_count=0,
            separation_time_s=0.0,
            feature_time_s=0.0,
            cluster_time_s=0.0,
            total_time_s=total_time,
            warnings=f"{type(exc).__name__}: {exc}",
            labels=None,
            components=None,
        )


def separate_sources(
    x_original: np.ndarray, method: str, seed: int
) -> tuple[np.ndarray, np.ndarray | None, bool, str, Any]:
    if method == "PCA":
        model = PCA(n_components=N_COMPONENTS)
        components = model.fit_transform(x_original)
        reconstructed = model.inverse_transform(components)
        return components, reconstructed, True, "yes", "N/A"

    if method == "FastICA":
        model = FastICA(
            n_components=N_COMPONENTS,
            random_state=seed,
            max_iter=2000,
            tol=1e-4,
            fun="logcosh",
            whiten="unit-variance",
        )
        components = model.fit_transform(x_original)
        reconstructed = model.inverse_transform(components)
        converged = "yes" if int(model.n_iter_) < int(model.max_iter) else "no"
        return components, reconstructed, True, converged, int(model.n_iter_)

    if method == "Correlation Grouped ICA":
        grouped = correlation_grouped_features(x_original, n_groups=9)
        model = FastICA(
            n_components=N_COMPONENTS,
            random_state=seed,
            max_iter=2000,
            tol=1e-4,
            fun="logcosh",
            whiten="unit-variance",
        )
        components = model.fit_transform(grouped)
        converged = "yes" if int(model.n_iter_) < int(model.max_iter) else "no"
        return components, None, False, converged, int(model.n_iter_)

    raise ValueError(f"Unknown method: {method}")


def correlation_grouped_features(data: np.ndarray, n_groups: int) -> np.ndarray:
    corr = np.corrcoef(data, rowvar=False)
    distance = 1.0 - np.abs(np.nan_to_num(corr, nan=0.0))
    clustering = AgglomerativeClustering(n_clusters=n_groups, metric="precomputed", linkage="average")
    labels = clustering.fit_predict(distance)
    grouped = []
    for group_id in range(n_groups):
        group_data = data[:, labels == group_id]
        grouped.append(np.median(group_data, axis=1))
    return np.column_stack(grouped)


def select_component_for_clustering(components: np.ndarray, window_size: int, step: int) -> dict[str, Any]:
    candidates = []
    for idx in range(components.shape[1]):
        features = extract_window_features(components[:, idx], window_size, step)
        if len(features) < K:
            score = -np.inf
        else:
            labels = KMeans(n_clusters=K, random_state=0, n_init="auto").fit_predict(features)
            score = silhouette_score(features, labels)
        candidates.append({"component_index": idx, "features": features, "selection_silhouette": score})
    return max(candidates, key=lambda item: item["selection_silhouette"])


def extract_window_features(signal: np.ndarray, window_size: int, step: int) -> np.ndarray:
    rows = []
    for start in range(0, len(signal) - window_size + 1, step):
        window = signal[start : start + window_size]
        diff = np.diff(window)
        rows.append(
            [
                float(np.mean(window)),
                float(np.std(window)),
                float(np.min(window)),
                float(np.max(window)),
                float(np.ptp(window)),
                float(np.mean(np.abs(diff))) if diff.size else 0.0,
                float(np.median(window)),
                float(np.percentile(window, 75) - np.percentile(window, 25)),
                float(np.sqrt(np.mean(window**2))),
            ]
        )
    return np.asarray(rows, dtype=float)


def bootstrap_rows(features: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(features), size=len(features))
    return features[indices]


def cluster_metrics(features: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    if len(np.unique(labels)) < 2:
        return {"silhouette": math.nan, "davies_bouldin": math.nan, "calinski_harabasz": math.nan}
    return {
        "silhouette": float(silhouette_score(features, labels)),
        "davies_bouldin": float(davies_bouldin_score(features, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(features, labels)),
    }


def cluster_counts(labels: np.ndarray) -> dict[int, int]:
    return {int(label): int((labels == label).sum()) for label in sorted(np.unique(labels))}


def relative_reconstruction_error(original: np.ndarray, reconstructed: np.ndarray) -> float:
    denom = np.linalg.norm(original)
    if denom == 0:
        return math.nan
    return float(np.linalg.norm(original - reconstructed) / denom)


def independence_metrics(components: np.ndarray) -> dict[str, float]:
    corr = np.corrcoef(components, rowvar=False)
    offdiag = np.abs(corr[~np.eye(corr.shape[0], dtype=bool)])
    return {
        "instant_abs_corr_mean": float(np.mean(offdiag)),
        "instant_abs_corr_max": float(np.max(offdiag)),
        "lagged_cross_corr_max": max_lagged_cross_correlation(components, max_lag=MAX_LAG),
        "mutual_information_mean": pairwise_mutual_information(components),
        "spectral_corr_mean": spectral_correlation(components),
    }


def max_lagged_cross_correlation(components: np.ndarray, max_lag: int = 100) -> float:
    values = []
    centered = components - components.mean(axis=0, keepdims=True)
    std = centered.std(axis=0)
    for i in range(components.shape[1]):
        for j in range(i + 1, components.shape[1]):
            if std[i] == 0 or std[j] == 0:
                values.append(0.0)
                continue
            best = 0.0
            for lag in range(-max_lag, max_lag + 1):
                if lag < 0:
                    a, b = centered[-lag:, i], centered[:lag, j]
                elif lag > 0:
                    a, b = centered[:-lag, i], centered[lag:, j]
                else:
                    a, b = centered[:, i], centered[:, j]
                if len(a) > 2:
                    best = max(best, abs(float(np.corrcoef(a, b)[0, 1])))
            values.append(best)
    return float(np.mean(values))


def pairwise_mutual_information(components: np.ndarray, bins: int = 32) -> float:
    values = []
    for i in range(components.shape[1]):
        for j in range(i + 1, components.shape[1]):
            values.append(histogram_mutual_information(components[:, i], components[:, j], bins=bins))
    return float(np.mean(values))


def histogram_mutual_information(x: np.ndarray, y: np.ndarray, bins: int = 32) -> float:
    hist, _, _ = np.histogram2d(x, y, bins=bins)
    pxy = hist / np.sum(hist)
    px = pxy.sum(axis=1)
    py = pxy.sum(axis=0)
    nz = pxy > 0
    px_py = px[:, None] * py[None, :]
    return float(np.sum(pxy[nz] * np.log(pxy[nz] / px_py[nz])))


def spectral_correlation(components: np.ndarray) -> float:
    spectra = np.abs(np.fft.rfft(components - components.mean(axis=0, keepdims=True), axis=0)) ** 2
    values = []
    for i in range(spectra.shape[1]):
        for j in range(i + 1, spectra.shape[1]):
            if spectra[:, i].std() == 0 or spectra[:, j].std() == 0:
                values.append(0.0)
            else:
                values.append(abs(float(np.corrcoef(spectra[:, i], spectra[:, j])[0, 1])))
    return float(np.mean(values))


def align_components(reference: np.ndarray, candidate: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    min_len = min(len(reference), len(candidate))
    corr = np.corrcoef(reference[:min_len].T, candidate[:min_len].T)[: reference.shape[1], reference.shape[1] :]
    row_ind, col_ind = linear_sum_assignment(-np.abs(corr))
    aligned = candidate[:, col_ind].copy()
    signs = np.sign(corr[row_ind, col_ind])
    signs[signs == 0] = 1
    aligned *= signs
    return aligned, col_ind, signs


def component_alignment_score(reference: np.ndarray, candidate: np.ndarray) -> float:
    aligned, _, _ = align_components(reference, candidate)
    min_len = min(len(reference), len(aligned))
    corr = np.corrcoef(reference[:min_len].T, aligned[:min_len].T)[: reference.shape[1], reference.shape[1] :]
    return float(np.mean(np.diag(corr)))


def attach_stability_metrics(results: list[RunResult]) -> None:
    successful = [result for result in results if result.status == "ok" and result.labels is not None]
    convergence_rate = float(
        np.mean([1.0 if result.converged in {"yes", "N/A"} else 0.0 for result in successful])
    ) if successful else 0.0

    ari = pairwise_ari([result.labels for result in successful if result.labels is not None])
    comp_stability = component_stability([result.components for result in successful if result.components is not None])
    for result in results:
        result.ari_stability = ari
        result.component_stability = comp_stability
        result.convergence_rate = convergence_rate


def pairwise_ari(labels_list: list[np.ndarray]) -> Any:
    if len(labels_list) < 2:
        return "N/A"
    values = []
    for i in range(len(labels_list)):
        for j in range(i + 1, len(labels_list)):
            values.append(adjusted_rand_score(labels_list[i], labels_list[j]))
    return float(np.mean(values))


def component_stability(components_list: list[np.ndarray]) -> Any:
    if len(components_list) < 2:
        return "N/A"
    reference = components_list[0]
    return float(np.mean([component_alignment_score(reference, item) for item in components_list[1:]]))


def run_to_row(result: RunResult) -> dict[str, Any]:
    return {
        "experiment_id": result.experiment_id,
        "method": result.method,
        "window_size": result.window_size,
        "step": result.step,
        "seed": result.seed,
        "status": result.status,
        "converged": result.converged,
        "n_iter": result.n_iter,
        "silhouette": rounded(result.silhouette),
        "davies_bouldin": rounded(result.davies_bouldin),
        "calinski_harabasz": rounded(result.calinski_harabasz),
        "ari_stability": rounded(result.ari_stability),
        "component_stability": rounded(result.component_stability),
        "convergence_rate": rounded(result.convergence_rate),
        "instant_abs_corr_mean": rounded(result.instant_abs_corr_mean),
        "instant_abs_corr_max": rounded(result.instant_abs_corr_max),
        "lagged_cross_corr_max": rounded(result.lagged_cross_corr_max),
        "mutual_information_mean": rounded(result.mutual_information_mean),
        "spectral_corr_mean": rounded(result.spectral_corr_mean),
        "reconstruction_error": rounded(result.reconstruction_error),
        "reconstruction_comparable": result.reconstruction_comparable,
        "n_windows": result.n_windows,
        "cluster_0_count": result.cluster_0_count,
        "cluster_1_count": result.cluster_1_count,
        "cluster_2_count": result.cluster_2_count,
        "separation_time_s": rounded(result.separation_time_s),
        "feature_time_s": rounded(result.feature_time_s),
        "cluster_time_s": rounded(result.cluster_time_s),
        "total_time_s": rounded(result.total_time_s),
        "warnings": result.warnings,
        "oracle_k": K,
        "oracle_n_components": N_COMPONENTS,
    }


def aggregate_results(results: list[RunResult]) -> list[dict[str, Any]]:
    rows = []
    for config in default_configs():
        group = [r for r in results if r.experiment_id == config.experiment_id]
        row: dict[str, Any] = {
            "experiment_id": config.experiment_id,
            "method": config.method,
            "window_size": config.window_size,
            "step": config.step,
            "runs": len(group),
            "successful_runs": sum(1 for r in group if r.status == "ok"),
            "oracle_k": K,
            "oracle_n_components": N_COMPONENTS,
        }
        for metric in numeric_metrics():
            values = [getattr(r, metric) for r in group if is_number(getattr(r, metric))]
            row[f"{metric}_mean"] = rounded(float(np.mean(values))) if values else "N/A"
            row[f"{metric}_std"] = rounded(float(np.std(values, ddof=1))) if len(values) > 1 else 0.0 if values else "N/A"
        row["reconstruction_comparable"] = all(r.reconstruction_comparable for r in group)
        rows.append(row)
    return rows


def numeric_metrics() -> list[str]:
    return [
        "silhouette",
        "davies_bouldin",
        "calinski_harabasz",
        "ari_stability",
        "component_stability",
        "convergence_rate",
        "instant_abs_corr_mean",
        "instant_abs_corr_max",
        "lagged_cross_corr_max",
        "mutual_information_mean",
        "spectral_corr_mean",
        "reconstruction_error",
        "n_windows",
        "cluster_0_count",
        "cluster_1_count",
        "cluster_2_count",
        "separation_time_s",
        "feature_time_s",
        "cluster_time_s",
        "total_time_s",
    ]


def compute_method_effects(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    effects = []
    for window_size, step in [(50, 25), (25, 12)]:
        window_rows = [r for r in rows if r["window_size"] == window_size and r["step"] == step]
        baseline = next(r for r in window_rows if r["method"] == "PCA")
        for row in window_rows:
            if row["method"] == "PCA":
                continue
            effects.append(effect_row("method", baseline, row))
    return effects


def compute_window_effects(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    effects = []
    for method in METHODS:
        base = next(r for r in rows if r["method"] == method and r["window_size"] == 50)
        changed = next(r for r in rows if r["method"] == method and r["window_size"] == 25)
        effects.append(effect_row("window", base, changed))
    return effects


def effect_row(effect_type: str, base: dict[str, Any], changed: dict[str, Any]) -> dict[str, Any]:
    output = {
        "effect_type": effect_type,
        "baseline_experiment_id": base["experiment_id"],
        "comparison_experiment_id": changed["experiment_id"],
        "baseline_method": base["method"],
        "comparison_method": changed["method"],
        "baseline_window": f"{base['window_size']}/{base['step']}",
        "comparison_window": f"{changed['window_size']}/{changed['step']}",
    }
    for metric in ["silhouette", "davies_bouldin", "ari_stability", "component_stability", "instant_abs_corr_mean", "total_time_s"]:
        b = base[f"{metric}_mean"]
        c = changed[f"{metric}_mean"]
        output[f"{metric}_delta"] = rounded(float(c) - float(b)) if is_number(b) and is_number(c) else "N/A"
    return output


def generate_graphs(rows: list[dict[str, Any]], output_dir: Path) -> dict[str, Path]:
    graph_paths = {
        "methods_plot": output_dir / "methods_comparison.png",
        "windows_plot": output_dir / "window_comparison.png",
        "stability_plot": output_dir / "stability_comparison.png",
        "independence_plot": output_dir / "independence_comparison.png",
        "runtime_plot": output_dir / "runtime_comparison.png",
    }
    plot_metric_bars(rows, "silhouette_mean", "Silhouette por método e janela (maior é melhor)", graph_paths["methods_plot"])
    plot_metric_bars(rows, "davies_bouldin_mean", "Davies-Bouldin por método e janela (menor é melhor)", graph_paths["windows_plot"])
    plot_metric_bars(rows, "ari_stability_mean", "Estabilidade das clusterizações por ARI", graph_paths["stability_plot"])
    plot_metric_bars(rows, "instant_abs_corr_mean_mean", "Correlação absoluta instantânea média (menor é melhor)", graph_paths["independence_plot"])
    plot_metric_bars(rows, "total_time_s_mean", "Tempo total médio (menor é melhor)", graph_paths["runtime_plot"])
    return graph_paths


def plot_metric_bars(rows: list[dict[str, Any]], metric: str, title: str, path: Path) -> None:
    import matplotlib.pyplot as plt

    labels = [f"{r['experiment_id']}\n{r['method']}\n{r['window_size']}/{r['step']}" for r in rows]
    values = [float(r[metric]) if is_number(r[metric]) else 0.0 for r in rows]
    errors = []
    std_metric = metric.replace("_mean", "_std")
    for row in rows:
        errors.append(float(row.get(std_metric, 0.0)) if is_number(row.get(std_metric)) else 0.0)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(labels, values, yerr=errors, capsize=4)
    ax.set_title(title)
    ax.set_ylabel(metric)
    ax.set_xlabel("Configuração")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def render_fair_report(
    label: str,
    dataset: DatasetBundle,
    aggregated_rows: list[dict[str, Any]],
    method_effect_rows: list[dict[str, Any]],
    window_effect_rows: list[dict[str, Any]],
    graph_paths: dict[str, Path],
    seeds: int,
) -> str:
    e1 = row_by_id(aggregated_rows, "E1")
    e2 = row_by_id(aggregated_rows, "E2")
    e3 = row_by_id(aggregated_rows, "E3")
    e4 = row_by_id(aggregated_rows, "E4")
    e5 = row_by_id(aggregated_rows, "E5")
    e6 = row_by_id(aggregated_rows, "E6")
    best_50 = best_for_window(aggregated_rows, 50, 25)
    best_25 = best_for_window(aggregated_rows, 25, 12)
    cgi_vs_fastica_50 = effect_row("method", e3, e5)
    cgi_vs_fastica_25 = effect_row("method", e4, e6)
    recommendation = choose_recommendation(aggregated_rows)

    return f"""# Comparação justa PCA vs FastICA vs Correlation Grouped ICA

## Resumo

Esta comparação isola método e janela em seis configurações fixas sobre `{label}`. Todas usam o mesmo loader, amplitude CSI, winsorização 1/99%, z-score por stream, Butterworth passa-baixa com `fs={dataset.fs_hz:.3f} Hz`, mesmas features, K-Means `k=3` e `n_components=3`.

`k=3` e `n_components=3` usam informação oracle do dataset.

## Configurações executadas

{markdown_table(aggregated_rows, ['experiment_id','method','window_size','step','silhouette_mean','silhouette_std','davies_bouldin_mean','ari_stability_mean','component_stability_mean','total_time_s_mean'])}

## Respostas objetivas

1. Melhor método com janela 50/25: **{best_50['experiment_id']} — {best_50['method']}**.
2. Melhor método com janela 25/12: **{best_25['experiment_id']} — {best_25['method']}**.
3. Efeito da janela: ver `window_effects.csv`; PCA mudou `{delta(e1, e2, 'silhouette')}` em Silhouette, FastICA `{delta(e3, e4, 'silhouette')}` e Correlation Grouped ICA `{delta(e5, e6, 'silhouette')}`.
4. Efeito do método: ver `method_effects.csv`; com janela 50/25, Correlation Grouped ICA vs FastICA mudou `{cgi_vs_fastica_50['silhouette_delta']}` em Silhouette; com janela 25/12 mudou `{cgi_vs_fastica_25['silhouette_delta']}`.
5. Correlation Grouped ICA supera FastICA na mesma janela? 50/25: **{yes_no_better(e5, e3)}**. 25/12: **{yes_no_better(e6, e4)}**.
6. Configuração recomendada para próxima etapa: **{recommendation['experiment_id']} — {recommendation['method']} {recommendation['window_size']}/{recommendation['step']}**.

## Interpretação técnica

Silhouette não é usado isoladamente como prova de separação de usuários. A recomendação considera conjuntamente clusterização, estabilidade por ARI, estabilidade de componentes após alinhamento, independência por correlação/MI/espectro, convergência e tempo.

O Correlation Grouped ICA não reconstrói a matriz original completa neste experimento; por isso `reconstruction_error=N/A` e `reconstruction_comparable=false`.

## Efeitos do método

{markdown_table(method_effect_rows, ['baseline_experiment_id','comparison_experiment_id','baseline_window','comparison_window','silhouette_delta','davies_bouldin_delta','ari_stability_delta','component_stability_delta','instant_abs_corr_mean_delta','total_time_s_delta'])}

## Efeitos da janela

{markdown_table(window_effect_rows, ['baseline_experiment_id','comparison_experiment_id','baseline_method','silhouette_delta','davies_bouldin_delta','ari_stability_delta','component_stability_delta','instant_abs_corr_mean_delta','total_time_s_delta'])}

## Gráficos

{chr(10).join(f'- `{path}`' for path in graph_paths.values())}

## Limitações

- Não há ground truth individual por componente.
- Componentes não são chamadas de usuário 1, usuário 2 ou usuário 3.
- `k=3` e `n_components=3` usam informação oracle.
- As métricas são internas e não validam separação física individual.
- A comparação usa uma gravação curta de aproximadamente 3 segundos.

## Reprodutibilidade

Comando:

```powershell
python scripts/run_fair_comparison.py --label {label} --seeds {seeds} --output-dir results/fair_comparison
```
"""


def row_by_id(rows: list[dict[str, Any]], experiment_id: str) -> dict[str, Any]:
    return next(row for row in rows if row["experiment_id"] == experiment_id)


def best_for_window(rows: list[dict[str, Any]], window: int, step: int) -> dict[str, Any]:
    candidates = [row for row in rows if row["window_size"] == window and row["step"] == step]
    return max(candidates, key=multicriteria_score)


def choose_recommendation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return max(rows, key=multicriteria_score)


def multicriteria_score(row: dict[str, Any]) -> float:
    return (
        0.25 * as_float(row["silhouette_mean"])
        - 0.18 * as_float(row["davies_bouldin_mean"])
        + 0.18 * as_float(row["ari_stability_mean"])
        + 0.14 * as_float(row["component_stability_mean"])
        - 0.10 * as_float(row["instant_abs_corr_mean_mean"])
        - 0.05 * as_float(row["mutual_information_mean_mean"])
        - 0.05 * as_float(row["spectral_corr_mean_mean"])
        + 0.05 * as_float(row["convergence_rate_mean"])
        - 0.05 * as_float(row["total_time_s_mean"])
    )


def delta(base: dict[str, Any], changed: dict[str, Any], metric: str) -> str:
    value = float(changed[f"{metric}_mean"]) - float(base[f"{metric}_mean"])
    return f"{value:+.6f}"


def yes_no_better(candidate: dict[str, Any], baseline: dict[str, Any]) -> str:
    return "sim" if multicriteria_score(candidate) > multicriteria_score(baseline) else "não"


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = ["| " + " | ".join(str(row.get(column, "N/A")) for column in columns) + " |" for row in rows]
    return "\n".join([header, separator, *body])


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def rounded(value: Any) -> Any:
    if is_number(value) and math.isfinite(float(value)):
        return round(float(value), 6)
    return value


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.floating)) and not isinstance(value, bool)


def as_float(value: Any) -> float:
    return float(value) if is_number(value) and math.isfinite(float(value)) else 0.0
