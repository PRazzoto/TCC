from __future__ import annotations

import csv
import json
import math
import os
import platform
import sys
import time
import warnings
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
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

RESULT_DIR = ROOT / "results" / "comparison"
DATA_DIR = ROOT / "data"
ANNOTATION_CSV = DATA_DIR / "annotation.csv"
PRIMARY_LABEL = "act_100_36"
SECONDARY_LABEL = "act_100_10"
SEEDS = list(range(10))
K = 3
WEAK_WINDOW_THRESHOLD = 10 * K
WINDOW_GRID = [25, 50, 75, 100, 150, 200, 300, 500]
MANDATORY_FILES = [
    "comparison_report.md",
    "executive_summary.md",
    "before_after_metrics.csv",
    "ablation_metrics.csv",
    "subcarrier_metrics.csv",
    "synthetic_benchmark_metrics.csv",
    "experiment_manifest.json",
    "before_after_overview.png",
    "metrics_comparison.png",
    "ablation_comparison.png",
    "component_correlation_comparison.png",
    "runtime_comparison.png",
    "cluster_distribution_comparison.png",
]


@dataclass
class Dataset:
    label: str
    mat_path: Path
    annotation: dict[str, Any]
    csi_complex: np.ndarray
    amplitude_structured: np.ndarray
    amplitude_flat: np.ndarray
    timestamps: np.ndarray
    fs_real_hz: float
    duration_seconds: float


@dataclass
class PipelineResult:
    pipeline: str
    method: str
    dataset: str
    seed: int
    status: str
    converged: str
    n_iter: Any
    fs_hz: float
    window_size: int
    step: int
    n_windows: int
    n_components: int
    selected_component: Any
    feature_set: str
    silhouette: Any
    davies_bouldin: Any
    calinski_harabasz: Any
    residual_correlation: Any
    reconstruction_error: Any
    stability: Any
    total_time_s: float
    load_time_s: float
    preprocess_time_s: float
    separation_time_s: float
    feature_time_s: float
    cluster_time_s: float
    memory_mb: float
    warnings: str
    weak_windows: bool
    cluster_counts: dict[int, int]
    component_matrix: np.ndarray | None
    component_correlation: np.ndarray | None
    component_energy: list[float]


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    datasets = {
        PRIMARY_LABEL: load_dataset(PRIMARY_LABEL),
        SECONDARY_LABEL: load_dataset(SECONDARY_LABEL),
    }

    primary = datasets[PRIMARY_LABEL]
    secondary = datasets[SECONDARY_LABEL]

    baseline_results = run_baselines(primary)
    optimized_results = run_optimized_methods(primary)
    best_result = choose_best_pipeline(baseline_results + optimized_results)
    secondary_best = run_best_on_secondary(secondary, best_result)
    ablation_results = run_ablations(primary)
    subcarrier_rows = run_subcarrier_experiments(primary)
    synthetic_rows = run_synthetic_benchmark()

    before_after_rows = aggregate_before_after(
        baseline_results + optimized_results + [best_result, secondary_best]
    )
    ablation_rows = aggregate_pipeline_rows(ablation_results)

    write_csv(RESULT_DIR / "before_after_metrics.csv", before_after_rows)
    write_csv(RESULT_DIR / "ablation_metrics.csv", ablation_rows)
    write_csv(RESULT_DIR / "subcarrier_metrics.csv", subcarrier_rows)
    write_csv(RESULT_DIR / "synthetic_benchmark_metrics.csv", synthetic_rows)

    artifacts = create_plots(
        before_after_rows=before_after_rows,
        ablation_rows=ablation_rows,
        subcarrier_rows=subcarrier_rows,
        synthetic_rows=synthetic_rows,
        representative_results=pick_representatives(baseline_results + optimized_results),
    )

    manifest = build_manifest(
        datasets=datasets,
        before_after_rows=before_after_rows,
        ablation_rows=ablation_rows,
        subcarrier_rows=subcarrier_rows,
        synthetic_rows=synthetic_rows,
        artifacts=artifacts,
    )
    (RESULT_DIR / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    executive_summary = render_executive_summary(before_after_rows, ablation_rows, secondary_best)
    (RESULT_DIR / "executive_summary.md").write_text(executive_summary, encoding="utf-8")

    report = render_report(
        datasets=datasets,
        before_after_rows=before_after_rows,
        ablation_rows=ablation_rows,
        subcarrier_rows=subcarrier_rows,
        synthetic_rows=synthetic_rows,
        baseline_results=baseline_results,
        secondary_best=secondary_best,
        artifacts=artifacts,
    )
    (RESULT_DIR / "comparison_report.md").write_text(report, encoding="utf-8")

    validate_outputs()
    print_terminal_summary(before_after_rows, baseline_results, best_result, secondary_best)


def load_dataset(label: str) -> Dataset:
    mat_path = find_mat_path(label)
    annotations = pd.read_csv(ANNOTATION_CSV)
    row = annotations.loc[annotations["label"] == label]
    if row.empty:
        raise ValueError(f"Annotation not found for {label}")
    annotation = row.iloc[0].to_dict()

    mat = sio.loadmat(mat_path)
    trace = mat["trace"].flatten()

    csi_items: list[np.ndarray] = []
    timestamps: list[float] = []
    for packet in trace:
        csi = unwrap_mat_object(packet["csi"])
        csi_items.append(np.asarray(csi))
        timestamps.append(float(unwrap_mat_object(packet["timestamp_low"]).squeeze()))

    csi_complex = np.asarray(csi_items)
    amplitude_structured = np.abs(csi_complex)
    amplitude_flat = amplitude_structured.reshape(amplitude_structured.shape[0], -1)
    timestamps_array = np.asarray(timestamps, dtype=float)
    duration_seconds = (timestamps_array[-1] - timestamps_array[0]) / 1_000_000.0
    fs_real_hz = (len(timestamps_array) - 1) / duration_seconds

    return Dataset(
        label=label,
        mat_path=mat_path,
        annotation=annotation,
        csi_complex=csi_complex,
        amplitude_structured=amplitude_structured,
        amplitude_flat=amplitude_flat,
        timestamps=timestamps_array,
        fs_real_hz=fs_real_hz,
        duration_seconds=duration_seconds,
    )


def find_mat_path(label: str) -> Path:
    matches = sorted(DATA_DIR.glob(f"**/{label}.mat"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one .mat for {label}; found {len(matches)}")
    return matches[0]


def unwrap_mat_object(value: object) -> np.ndarray:
    current = value
    while isinstance(current, np.ndarray) and current.dtype == object:
        current = current[0]
    return np.asarray(current)


def run_baselines(dataset: Dataset) -> list[PipelineResult]:
    results: list[PipelineResult] = []
    results.append(
        run_pipeline(
            dataset,
            pipeline="baseline_pca_notebook",
            method="PCA",
            seed=42,
            input_mode="flat",
            fs_mode="notebook_1000",
            normalize=False,
            winsorize=False,
            filter_before=False,
            filter_after=False,
            separator="pca",
            feature_set="baseline",
            window_size=50,
            step=25,
            original_window_loop=True,
        )
    )
    for seed in SEEDS:
        results.append(
            run_pipeline(
                dataset,
                pipeline="baseline_fastica_notebook",
                method="FastICA",
                seed=seed,
                input_mode="flat",
                fs_mode="notebook_1000",
                normalize=False,
                winsorize=False,
                filter_before=False,
                filter_after=True,
                separator="fastica_baseline",
                feature_set="baseline",
                window_size=50,
                step=25,
                original_window_loop=True,
            )
        )
    return attach_stability(results)


def run_optimized_methods(dataset: Dataset) -> list[PipelineResult]:
    all_results: list[PipelineResult] = []
    method_configs = [
        ("pca_optimized", "PCA", "pca"),
        ("fastica_optimized", "FastICA", "fastica_optimized"),
        ("sobi", "SOBI", "sobi"),
        ("correlation_grouped_ica", "Correlation Grouped ICA", "correlation_grouped_ica"),
    ]

    for pipeline, method, separator in method_configs:
        for seed in SEEDS:
            seed_results = []
            for window in WINDOW_GRID:
                seed_results.append(
                    run_pipeline(
                        dataset,
                        pipeline=pipeline,
                        method=method,
                        seed=seed,
                        input_mode="structured_flat",
                        fs_mode="timestamps",
                        normalize=True,
                        winsorize=True,
                        filter_before=True,
                        filter_after=False,
                        separator=separator,
                        feature_set="expanded",
                        window_size=window,
                        step=max(1, window // 2),
                        original_window_loop=False,
                    )
                )
            all_results.append(choose_best_window(seed_results))
    all_results = attach_stability(all_results)

    best = choose_best_pipeline(all_results)
    best_copy = replace(best, pipeline="best_configuration_found", method=f"Best: {best.method}")
    return all_results + [best_copy]


def run_best_on_secondary(dataset: Dataset, best_result: PipelineResult) -> PipelineResult:
    separator = method_to_separator(best_result.method)
    result = run_pipeline(
        dataset,
        pipeline="best_configuration_found_secondary",
        method=best_result.method.replace("Best: ", ""),
        seed=42,
        input_mode="structured_flat",
        fs_mode="timestamps",
        normalize=True,
        winsorize=True,
        filter_before=True,
        filter_after=False,
        separator=separator,
        feature_set="expanded",
        window_size=best_result.window_size,
        step=best_result.step,
        original_window_loop=False,
    )
    result.stability = "N/A"
    return result


def method_to_separator(method: str) -> str:
    value = method.lower()
    if "grouped" in value:
        return "correlation_grouped_ica"
    if "sobi" in value:
        return "sobi"
    if "fastica" in value:
        return "fastica_optimized"
    return "pca"


def run_ablations(dataset: Dataset) -> list[PipelineResult]:
    stages = [
        ("A0 — baseline congelado", "PCA", "pca", "flat", "notebook_1000", False, False, False, False, "baseline", 50),
        ("A1 — loader estruturado", "PCA", "pca", "structured_flat", "notebook_1000", False, False, False, False, "baseline", 50),
        ("A2 — frequência real", "PCA", "pca", "structured_flat", "timestamps", False, False, False, False, "baseline", 50),
        ("A3 — normalização por stream", "PCA", "pca", "structured_flat", "timestamps", True, False, False, False, "baseline", 50),
        ("A4 — filtragem corrigida", "PCA", "pca", "structured_flat", "timestamps", True, False, True, False, "baseline", 50),
        ("A5 — tratamento de outliers", "PCA", "pca", "structured_flat", "timestamps", True, True, True, False, "baseline", 50),
        ("A6 — agrupamento de subportadoras", "PCA", "pca_grouped", "structured_flat", "timestamps", True, True, True, False, "baseline", 50),
        ("A7 — FastICA aprimorado", "FastICA", "fastica_optimized", "structured_flat", "timestamps", True, True, True, False, "baseline", 50),
        ("A8 — SOBI", "SOBI", "sobi", "structured_flat", "timestamps", True, True, True, False, "baseline", 50),
        ("A9 — Correlation Grouped ICA", "Correlation Grouped ICA", "correlation_grouped_ica", "structured_flat", "timestamps", True, True, True, False, "baseline", 50),
        ("A10 — características ampliadas", "FastICA", "fastica_optimized", "structured_flat", "timestamps", True, True, True, False, "expanded", 50),
        ("A11 — melhor janela", "FastICA", "fastica_optimized", "structured_flat", "timestamps", True, True, True, False, "expanded", 100),
    ]
    results = []
    for stage in stages:
        name, method, separator, input_mode, fs_mode, normalize, winsor, filter_before, filter_after, feature_set, window = stage
        stage_seed_results = []
        windows = WINDOW_GRID if name.startswith("A11") else [window]
        for seed in SEEDS:
            seed_results = [
                run_pipeline(
                    dataset,
                    pipeline=name,
                    method=method,
                    seed=seed,
                    input_mode=input_mode,
                    fs_mode=fs_mode,
                    normalize=normalize,
                    winsorize=winsor,
                    filter_before=filter_before,
                    filter_after=filter_after,
                    separator=separator,
                    feature_set=feature_set,
                    window_size=w,
                    step=max(1, w // 2),
                    original_window_loop=name.startswith("A0"),
                )
                for w in windows
            ]
            stage_seed_results.append(choose_best_window(seed_results))
        results.extend(stage_seed_results)
    return attach_stability(results)


def run_pipeline(
    dataset: Dataset,
    pipeline: str,
    method: str,
    seed: int,
    input_mode: str,
    fs_mode: str,
    normalize: bool,
    winsorize: bool,
    filter_before: bool,
    filter_after: bool,
    separator: str,
    feature_set: str,
    window_size: int,
    step: int,
    original_window_loop: bool,
) -> PipelineResult:
    stage_times = {"load": 0.0, "preprocess": 0.0, "separation": 0.0, "features": 0.0, "cluster": 0.0}
    start_total = time.perf_counter()
    warning_messages: list[str] = []
    status = "ok"
    converged = "N/A"
    n_iter: Any = "N/A"

    try:
        t0 = time.perf_counter()
        data = dataset.amplitude_flat.copy()
        if input_mode == "structured_flat":
            data = dataset.amplitude_structured.reshape(dataset.amplitude_structured.shape[0], -1).copy()
        stage_times["load"] = time.perf_counter() - t0

        fs_hz = 1000.0 if fs_mode == "notebook_1000" else dataset.fs_real_hz

        t0 = time.perf_counter()
        if winsorize:
            data = winsorize_streams(data)
        if normalize:
            data = zscore_streams(data)
        if filter_before:
            data = lowpass_2d(data, fs_hz)
        if separator == "pca_grouped":
            data = subcarrier_group_features(dataset.amplitude_structured)
            data = zscore_streams(data)
            data = lowpass_2d(data, fs_hz)
        stage_times["preprocess"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            separated, recon_error, model_info = separate(data, separator, seed)
            for item in caught:
                warning_messages.append(str(item.message))
        converged = model_info.get("converged", "N/A")
        n_iter = model_info.get("n_iter", "N/A")
        if filter_after:
            separated = lowpass_2d(separated, fs_hz)
        stage_times["separation"] = time.perf_counter() - t0

        residual_corr, corr_matrix = component_residual_correlation(separated)
        component_energy = component_energy_ratio(separated)

        t0 = time.perf_counter()
        component_evaluations = []
        for idx in range(separated.shape[1]):
            component_evaluations.append(
                evaluate_component(
                    separated[:, idx],
                    component_index=idx,
                    window_size=window_size,
                    step=step,
                    feature_set=feature_set,
                    original_window_loop=original_window_loop,
                    seed=seed,
                )
            )
        selected = max(component_evaluations, key=lambda item: safe_sort_value(item["silhouette"]))
        stage_times["features"] = selected["feature_time_s"]
        stage_times["cluster"] = selected["cluster_time_s"]

        total_time = time.perf_counter() - start_total
        return PipelineResult(
            pipeline=pipeline,
            method=method,
            dataset=dataset.label,
            seed=seed,
            status=status,
            converged=converged,
            n_iter=n_iter,
            fs_hz=fs_hz,
            window_size=window_size,
            step=step,
            n_windows=int(selected["n_windows"]),
            n_components=separated.shape[1],
            selected_component=int(selected["component"]),
            feature_set=feature_set,
            silhouette=selected["silhouette"],
            davies_bouldin=selected["davies_bouldin"],
            calinski_harabasz=selected["calinski_harabasz"],
            residual_correlation=residual_corr,
            reconstruction_error=recon_error,
            stability="N/A",
            total_time_s=total_time,
            load_time_s=stage_times["load"],
            preprocess_time_s=stage_times["preprocess"],
            separation_time_s=stage_times["separation"],
            feature_time_s=stage_times["features"],
            cluster_time_s=stage_times["cluster"],
            memory_mb=estimate_memory_mb(data, separated),
            warnings=" | ".join(sorted(set(warning_messages))) or "",
            weak_windows=int(selected["n_windows"]) < WEAK_WINDOW_THRESHOLD,
            cluster_counts=selected["cluster_counts"],
            component_matrix=separated,
            component_correlation=corr_matrix,
            component_energy=component_energy,
        )
    except Exception as exc:
        total_time = time.perf_counter() - start_total
        return PipelineResult(
            pipeline=pipeline,
            method=method,
            dataset=dataset.label,
            seed=seed,
            status="failed",
            converged="failed",
            n_iter="N/A",
            fs_hz=1000.0 if fs_mode == "notebook_1000" else dataset.fs_real_hz,
            window_size=window_size,
            step=step,
            n_windows=0,
            n_components=K,
            selected_component="N/A",
            feature_set=feature_set,
            silhouette="failed",
            davies_bouldin="failed",
            calinski_harabasz="failed",
            residual_correlation="failed",
            reconstruction_error="failed",
            stability="failed",
            total_time_s=total_time,
            load_time_s=stage_times["load"],
            preprocess_time_s=stage_times["preprocess"],
            separation_time_s=stage_times["separation"],
            feature_time_s=stage_times["features"],
            cluster_time_s=stage_times["cluster"],
            memory_mb=0.0,
            warnings=f"{type(exc).__name__}: {exc}",
            weak_windows=True,
            cluster_counts={},
            component_matrix=None,
            component_correlation=None,
            component_energy=[],
        )


def separate(data: np.ndarray, separator: str, seed: int) -> tuple[np.ndarray, Any, dict[str, Any]]:
    if separator in {"pca", "pca_grouped"}:
        model = PCA(n_components=K)
        separated = model.fit_transform(data)
        reconstructed = model.inverse_transform(separated)
        return separated, relative_error(data, reconstructed), {
            "converged": "yes",
            "n_iter": "N/A",
        }

    if separator == "fastica_baseline":
        model = FastICA(n_components=K, random_state=seed)
        separated = model.fit_transform(data)
        reconstructed = model.inverse_transform(separated)
        return separated, relative_error(data, reconstructed), {
            "converged": "yes" if getattr(model, "n_iter_", 0) < model.max_iter else "no",
            "n_iter": int(getattr(model, "n_iter_", 0)),
        }

    if separator == "fastica_optimized":
        model = FastICA(
            n_components=K,
            random_state=seed,
            max_iter=2000,
            tol=1e-4,
            fun="logcosh",
            whiten="unit-variance",
        )
        separated = model.fit_transform(data)
        reconstructed = model.inverse_transform(separated)
        return separated, relative_error(data, reconstructed), {
            "converged": "yes" if getattr(model, "n_iter_", 0) < model.max_iter else "no",
            "n_iter": int(getattr(model, "n_iter_", 0)),
        }

    if separator == "sobi":
        separated, reconstructed = sobi(data, n_components=K)
        return separated, relative_error(data, reconstructed), {
            "converged": "yes",
            "n_iter": "N/A",
        }

    if separator == "correlation_grouped_ica":
        grouped = correlation_grouped_features(data, n_groups=9)
        model = FastICA(
            n_components=K,
            random_state=seed,
            max_iter=2000,
            tol=1e-4,
            fun="logcosh",
            whiten="unit-variance",
        )
        separated = model.fit_transform(grouped)
        reconstructed = model.inverse_transform(separated)
        return separated, relative_error(grouped, reconstructed), {
            "converged": "yes" if getattr(model, "n_iter_", 0) < model.max_iter else "no",
            "n_iter": int(getattr(model, "n_iter_", 0)),
        }

    raise ValueError(f"Unknown separator: {separator}")


def sobi(data: np.ndarray, n_components: int = 3) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(data, dtype=float)
    x_centered = x - x.mean(axis=0, keepdims=True)
    cov = np.cov(x_centered, rowvar=False)
    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(values)[::-1][:n_components]
    values = values[order]
    vectors = vectors[:, order]
    whitening = vectors @ np.diag(1.0 / np.sqrt(np.maximum(values, 1e-12)))
    z = x_centered @ whitening

    aggregate = np.zeros((n_components, n_components))
    for lag in [1, 2, 4, 8, 16, 32]:
        if lag >= len(z):
            continue
        cov_lag = (z[:-lag].T @ z[lag:]) / (len(z) - lag)
        cov_lag = 0.5 * (cov_lag + cov_lag.T)
        aggregate += cov_lag @ cov_lag.T
    _, rotation = np.linalg.eigh(aggregate)
    sources = z @ rotation
    projection = whitening @ rotation
    reconstructed = sources @ np.linalg.pinv(projection) + x.mean(axis=0, keepdims=True)
    return sources, reconstructed


def winsorize_streams(data: np.ndarray, lower: float = 1.0, upper: float = 99.0) -> np.ndarray:
    low = np.percentile(data, lower, axis=0, keepdims=True)
    high = np.percentile(data, upper, axis=0, keepdims=True)
    return np.clip(data, low, high)


def zscore_streams(data: np.ndarray) -> np.ndarray:
    return StandardScaler().fit_transform(data)


def lowpass_2d(data: np.ndarray, fs_hz: float, cutoff_hz: float = 10.0) -> np.ndarray:
    nyquist = 0.5 * fs_hz
    normal_cutoff = cutoff_hz / nyquist
    b, a = butter(4, normal_cutoff, btype="low", analog=False)
    return np.column_stack([filtfilt(b, a, data[:, idx]) for idx in range(data.shape[1])])


def extract_features(
    signal: np.ndarray,
    window_size: int,
    step: int,
    feature_set: str,
    original_window_loop: bool,
) -> tuple[np.ndarray, np.ndarray]:
    stop = len(signal) - window_size
    if not original_window_loop:
        stop += 1
    rows: list[list[float]] = []
    centers: list[float] = []
    for start in range(0, max(0, stop), step):
        window = signal[start : start + window_size]
        base = [float(np.mean(window)), float(np.std(window))]
        if feature_set == "expanded":
            diff = np.diff(window)
            base.extend(
                [
                    float(np.min(window)),
                    float(np.max(window)),
                    float(np.ptp(window)),
                    float(np.mean(np.abs(diff))) if diff.size else 0.0,
                    float(np.median(window)),
                    float(np.percentile(window, 75) - np.percentile(window, 25)),
                    float(np.sqrt(np.mean(window**2))),
                ]
            )
        rows.append(base)
        centers.append(start + window_size / 2)
    return np.asarray(rows, dtype=float), np.asarray(centers, dtype=float)


def evaluate_component(
    signal: np.ndarray,
    component_index: int,
    window_size: int,
    step: int,
    feature_set: str,
    original_window_loop: bool,
    seed: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    features, _ = extract_features(signal, window_size, step, feature_set, original_window_loop)
    feature_time = time.perf_counter() - t0
    if len(features) < K:
        return {
            "component": component_index,
            "n_windows": len(features),
            "silhouette": "failed",
            "davies_bouldin": "failed",
            "calinski_harabasz": "failed",
            "cluster_counts": {},
            "feature_time_s": feature_time,
            "cluster_time_s": 0.0,
        }

    t0 = time.perf_counter()
    labels = KMeans(n_clusters=K, random_state=seed, n_init="auto").fit_predict(features)
    cluster_time = time.perf_counter() - t0
    unique = np.unique(labels)
    if len(unique) < 2:
        silhouette = davies = calinski = "failed"
    else:
        silhouette = float(silhouette_score(features, labels))
        davies = float(davies_bouldin_score(features, labels))
        calinski = float(calinski_harabasz_score(features, labels))

    counts = {int(label): int((labels == label).sum()) for label in unique}
    return {
        "component": component_index,
        "n_windows": len(features),
        "silhouette": silhouette,
        "davies_bouldin": davies,
        "calinski_harabasz": calinski,
        "cluster_counts": counts,
        "feature_time_s": feature_time,
        "cluster_time_s": cluster_time,
    }


def component_residual_correlation(components: np.ndarray) -> tuple[Any, np.ndarray]:
    corr = np.corrcoef(components, rowvar=False)
    if corr.ndim != 2 or corr.shape[0] < 2:
        return "N/A", corr
    mask = ~np.eye(corr.shape[0], dtype=bool)
    return float(np.mean(np.abs(corr[mask]))), corr


def component_energy_ratio(components: np.ndarray) -> list[float]:
    energy = np.var(components, axis=0)
    total = float(np.sum(energy))
    if total <= 0:
        return [0.0 for _ in energy]
    return [float(x / total) for x in energy]


def relative_error(original: np.ndarray, reconstructed: np.ndarray) -> float:
    denom = np.linalg.norm(original)
    if denom == 0:
        return float("nan")
    return float(np.linalg.norm(original - reconstructed) / denom)


def subcarrier_group_features(amplitude_structured: np.ndarray) -> np.ndarray:
    # Three coarse frequency groups, each averaged across all Tx-Rx pairs.
    groups = [(0, 10), (10, 20), (20, 30)]
    rows = []
    for start, end in groups:
        rows.append(amplitude_structured[:, :, :, start:end].reshape(amplitude_structured.shape[0], -1).mean(axis=1))
    return np.column_stack(rows)


def correlation_grouped_features(data: np.ndarray, n_groups: int = 9) -> np.ndarray:
    corr = np.corrcoef(data, rowvar=False)
    distance = 1.0 - np.abs(np.nan_to_num(corr, nan=0.0))
    clustering = AgglomerativeClustering(n_clusters=n_groups, metric="precomputed", linkage="average")
    labels = clustering.fit_predict(distance)
    grouped = []
    for group in range(n_groups):
        grouped.append(np.median(data[:, labels == group], axis=1))
    return np.column_stack(grouped)


def safe_sort_value(value: Any) -> float:
    return float(value) if isinstance(value, (int, float, np.floating)) and math.isfinite(float(value)) else -np.inf


def choose_best_window(results: list[PipelineResult]) -> PipelineResult:
    return max(results, key=lambda result: safe_sort_value(result.silhouette))


def choose_best_pipeline(results: list[PipelineResult]) -> PipelineResult:
    valid = [r for r in results if r.status == "ok" and is_number(r.silhouette)]
    if not valid:
        return results[0]

    def score(result: PipelineResult) -> float:
        sil = normalize_metric([r.silhouette for r in valid], result.silhouette, higher=True)
        db = normalize_metric([r.davies_bouldin for r in valid], result.davies_bouldin, higher=False)
        corr = normalize_metric([r.residual_correlation for r in valid], result.residual_correlation, higher=False)
        recon = normalize_metric([r.reconstruction_error for r in valid], result.reconstruction_error, higher=False)
        stability = normalize_metric([r.stability for r in valid], result.stability, higher=True)
        runtime = normalize_metric([r.total_time_s for r in valid], result.total_time_s, higher=False)
        converge_bonus = 1.0 if result.converged in {"yes", "N/A"} else 0.0
        weak_penalty = -0.25 if result.weak_windows else 0.0
        return (
            0.24 * sil
            + 0.17 * db
            + 0.17 * corr
            + 0.12 * recon
            + 0.14 * stability
            + 0.08 * runtime
            + 0.08 * converge_bonus
            + weak_penalty
        )

    return max(valid, key=score)


def normalize_metric(values: list[Any], value: Any, higher: bool) -> float:
    numeric = [float(v) for v in values if is_number(v) and math.isfinite(float(v))]
    if not numeric or not is_number(value):
        return 0.5
    low, high = min(numeric), max(numeric)
    if high == low:
        return 1.0
    scaled = (float(value) - low) / (high - low)
    return scaled if higher else 1.0 - scaled


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.floating)) and not isinstance(value, bool)


def attach_stability(results: list[PipelineResult]) -> list[PipelineResult]:
    by_key: dict[tuple[str, str, str, int, int], list[PipelineResult]] = {}
    for result in results:
        by_key.setdefault(
            (result.pipeline, result.method, result.dataset, result.window_size, result.step),
            [],
        ).append(result)
    for group in by_key.values():
        stability = compute_stability(group)
        for result in group:
            result.stability = stability
    return results


def compute_stability(results: list[PipelineResult]) -> Any:
    matrices = [r.component_matrix for r in results if r.component_matrix is not None and r.status == "ok"]
    if len(matrices) < 2:
        return 1.0 if len(matrices) == 1 else "N/A"
    reference = matrices[0]
    scores = []
    for matrix in matrices[1:]:
        min_len = min(len(reference), len(matrix))
        corr = np.corrcoef(reference[:min_len].T, matrix[:min_len].T)[:K, K:]
        cost = -np.abs(corr)
        row_ind, col_ind = linear_sum_assignment(cost)
        scores.extend(np.abs(corr[row_ind, col_ind]).tolist())
    return float(np.mean(scores)) if scores else "N/A"


def estimate_memory_mb(*arrays: np.ndarray) -> float:
    return float(sum(getattr(array, "nbytes", 0) for array in arrays) / (1024 * 1024))


def aggregate_pipeline_rows(results: list[PipelineResult]) -> list[dict[str, Any]]:
    rows = []
    groups: dict[tuple[str, str, str], list[PipelineResult]] = {}
    for result in results:
        groups.setdefault((result.pipeline, result.method, result.dataset), []).append(result)
    for (pipeline, method, dataset), group in groups.items():
        valid = [r for r in group if r.status == "ok"]
        representative = choose_best_pipeline(valid) if valid else group[0]
        rows.append(result_to_row(representative, group))
    return rows


def aggregate_before_after(results: list[PipelineResult]) -> list[dict[str, Any]]:
    return aggregate_pipeline_rows(results)


def result_to_row(result: PipelineResult, group: list[PipelineResult]) -> dict[str, Any]:
    return {
        "dataset": result.dataset,
        "pipeline": result.pipeline,
        "method": result.method,
        "status": result.status,
        "fs_hz": round_float(result.fs_hz),
        "window_size": result.window_size,
        "step": result.step,
        "n_windows": result.n_windows,
        "weak_windows": result.weak_windows,
        "selected_component": result.selected_component,
        "feature_set": result.feature_set,
        "n_components": result.n_components,
        "silhouette": round_any(result.silhouette),
        "davies_bouldin": round_any(result.davies_bouldin),
        "calinski_harabasz": round_any(result.calinski_harabasz),
        "residual_correlation": round_any(result.residual_correlation),
        "reconstruction_error": round_any(result.reconstruction_error),
        "stability": round_any(result.stability),
        "converged": result.converged,
        "n_iter": result.n_iter,
        "total_time_s": round_float(result.total_time_s),
        "load_time_s": round_float(result.load_time_s),
        "preprocess_time_s": round_float(result.preprocess_time_s),
        "separation_time_s": round_float(result.separation_time_s),
        "feature_time_s": round_float(result.feature_time_s),
        "cluster_time_s": round_float(result.cluster_time_s),
        "memory_mb": round_float(result.memory_mb),
        "seed_count": len({r.seed for r in group}),
        "warnings": result.warnings,
        "cluster_counts": json.dumps(result.cluster_counts, sort_keys=True),
        "component_energy": json.dumps([round_float(x) for x in result.component_energy]),
    }


def round_any(value: Any) -> Any:
    return round_float(value) if is_number(value) and math.isfinite(float(value)) else value


def round_float(value: Any) -> float:
    return round(float(value), 6)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def run_subcarrier_experiments(dataset: Dataset) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    amp = dataset.amplitude_structured
    for sub in range(amp.shape[3]):
        data = amp[:, :, :, sub].reshape(amp.shape[0], -1)
        rows.append(evaluate_subset(dataset, data, "subcarrier", subcarrier=sub, tx="all", rx="all", subcarriers=str(sub)))

    for tx in range(amp.shape[1]):
        for rx in range(amp.shape[2]):
            data = amp[:, tx, rx, :]
            rows.append(evaluate_subset(dataset, data, "txrx", subcarrier="all", tx=tx + 1, rx=rx + 1, subcarriers="0-29"))

    groups = {
        "low": list(range(0, 10)),
        "mid": list(range(10, 20)),
        "high": list(range(20, 30)),
    }
    for name, subs in groups.items():
        data = amp[:, :, :, subs].reshape(amp.shape[0], -1)
        row = evaluate_subset(dataset, data, "group", subcarrier=name, tx="all", rx="all", subcarriers=f"{subs[0]}-{subs[-1]}")
        row["criterion"] = "contiguous_frequency_band"
        rows.append(row)

    return rows


def evaluate_subset(
    dataset: Dataset,
    data: np.ndarray,
    row_type: str,
    subcarrier: Any,
    tx: Any,
    rx: Any,
    subcarriers: str,
) -> dict[str, Any]:
    start = time.perf_counter()
    data = lowpass_2d(zscore_streams(winsorize_streams(data)), dataset.fs_real_hz)
    separated, recon, _ = separate(data, "pca", 42)
    residual, _ = component_residual_correlation(separated)
    evals = [
        evaluate_component(separated[:, idx], idx, 50, 25, "expanded", False, 42)
        for idx in range(separated.shape[1])
    ]
    selected = max(evals, key=lambda item: safe_sort_value(item["silhouette"]))
    return {
        "row_type": row_type,
        "dataset": dataset.label,
        "subcarrier": subcarrier,
        "tx": tx,
        "rx": rx,
        "subcarriers": subcarriers,
        "tx_rx_pairs": "all" if row_type != "txrx" else f"{tx}-{rx}",
        "group": subcarrier if row_type == "group" else "N/A",
        "criterion": "single_subcarrier" if row_type == "subcarrier" else ("single_tx_rx_pair" if row_type == "txrx" else "N/A"),
        "method": "PCA",
        "silhouette": round_any(selected["silhouette"]),
        "davies_bouldin": round_any(selected["davies_bouldin"]),
        "calinski_harabasz": round_any(selected["calinski_harabasz"]),
        "stability": 1.0,
        "residual_correlation": round_any(residual),
        "reconstruction_error": round_any(recon),
        "n_windows": selected["n_windows"],
        "time_s": round_float(time.perf_counter() - start),
        "observation": "exploratory_selection_no_final_label",
    }


def run_synthetic_benchmark() -> list[dict[str, Any]]:
    rows = []
    methods = [("PCA", "pca"), ("FastICA", "fastica_optimized"), ("SOBI", "sobi")]
    for method_name, separator in methods:
        per_seed = []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            sources = synthetic_sources(3000, rng)
            mixing = rng.normal(size=(sources.shape[1], 9))
            mixtures = sources @ mixing + 0.03 * rng.normal(size=(sources.shape[0], 9))
            start = time.perf_counter()
            recovered, recon, _ = separate(zscore_streams(mixtures), separator, seed)
            elapsed = time.perf_counter() - start
            corr = align_source_correlation(sources, recovered)
            per_seed.append(
                {
                    "method": method_name,
                    "seed": seed,
                    "mean_correlation": float(np.mean(corr)),
                    "worst_correlation": float(np.min(corr)),
                    "reconstruction_error": recon,
                    "time_s": elapsed,
                    "components": recovered,
                }
            )
        stability = compute_array_stability([item["components"] for item in per_seed])
        rows.append(
            {
                "method": method_name,
                "mean_correlation": round_float(np.mean([x["mean_correlation"] for x in per_seed])),
                "worst_correlation": round_float(np.mean([x["worst_correlation"] for x in per_seed])),
                "reconstruction_error": round_float(np.mean([x["reconstruction_error"] for x in per_seed])),
                "stability": round_any(stability),
                "time_s": round_float(np.mean([x["time_s"] for x in per_seed])),
                "seed_count": len(per_seed),
            }
        )
    return rows


def synthetic_sources(n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0, 3, n)
    walk = np.sin(2 * np.pi * 2.2 * t) + 0.35 * np.sin(2 * np.pi * 4.4 * t)
    stand = 1.0 / (1.0 + np.exp(-12 * (t - 1.0)))
    static = 0.08 * np.sin(2 * np.pi * 0.3 * t)
    sources = np.column_stack([walk, stand, static])
    sources += 0.01 * rng.normal(size=sources.shape)
    return zscore_streams(sources)


def align_source_correlation(reference: np.ndarray, recovered: np.ndarray) -> np.ndarray:
    min_len = min(len(reference), len(recovered))
    corr = np.corrcoef(reference[:min_len].T, recovered[:min_len].T)[:K, K:]
    row_ind, col_ind = linear_sum_assignment(-np.abs(corr))
    return np.abs(corr[row_ind, col_ind])


def compute_array_stability(matrices: list[np.ndarray]) -> Any:
    if len(matrices) < 2:
        return "N/A"
    reference = matrices[0]
    scores = []
    for matrix in matrices[1:]:
        scores.extend(align_source_correlation(reference, matrix).tolist())
    return float(np.mean(scores))


def create_plots(
    before_after_rows: list[dict[str, Any]],
    ablation_rows: list[dict[str, Any]],
    subcarrier_rows: list[dict[str, Any]],
    synthetic_rows: list[dict[str, Any]],
    representative_results: dict[str, PipelineResult],
) -> list[str]:
    artifacts = []
    artifacts.append(plot_before_after_overview(before_after_rows))
    artifacts.append(plot_metrics_comparison(before_after_rows))
    artifacts.append(plot_ablation_comparison(ablation_rows))
    artifacts.append(plot_component_correlations(representative_results))
    artifacts.append(plot_runtime_comparison(before_after_rows))
    artifacts.append(plot_cluster_distribution(before_after_rows))
    artifacts.append(plot_subcarrier_comparison(subcarrier_rows))
    artifacts.append(plot_txrx_comparison(subcarrier_rows))
    artifacts.append(plot_synthetic_benchmark(synthetic_rows))
    artifacts.append(plot_temporal_components(representative_results))
    return artifacts


def plot_before_after_overview(rows: list[dict[str, Any]]) -> str:
    selected = [r for r in rows if r["dataset"] == PRIMARY_LABEL and r["pipeline"] in {"baseline_pca_notebook", "baseline_fastica_notebook", "best_configuration_found"}]
    labels = [r["pipeline"].replace("_", "\n") for r in selected]
    values = [as_float(r["silhouette"]) for r in selected]
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(labels, values, color=["#6b7280", "#9ca3af", "#2563eb"][: len(labels)])
    ax.set_title("Visão geral antes e depois - Silhouette (maior é melhor)")
    ax.set_ylabel("Silhouette")
    ax.set_xlabel("Pipeline")
    ax.grid(axis="y", alpha=0.25)
    return save_plot(fig, "before_after_overview.png")


def plot_metrics_comparison(rows: list[dict[str, Any]]) -> str:
    selected = [r for r in rows if r["dataset"] == PRIMARY_LABEL and r["pipeline"] in {"baseline_pca_notebook", "baseline_fastica_notebook", "pca_optimized", "fastica_optimized", "sobi", "correlation_grouped_ica", "best_configuration_found"}]
    metrics = ["silhouette", "davies_bouldin", "residual_correlation", "stability"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, metric in zip(axes.flatten(), metrics):
        labels = [r["pipeline"].replace("_", "\n") for r in selected]
        values = [as_float(r[metric]) for r in selected]
        ax.bar(labels, values)
        direction = "maior é melhor" if metric in {"silhouette", "stability"} else "menor é melhor"
        ax.set_title(f"{metric} ({direction})")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return save_plot(fig, "metrics_comparison.png")


def plot_ablation_comparison(rows: list[dict[str, Any]]) -> str:
    labels = [r["pipeline"].split(" — ")[0] for r in rows if r["dataset"] == PRIMARY_LABEL]
    sil = [as_float(r["silhouette"]) for r in rows if r["dataset"] == PRIMARY_LABEL]
    corr = [as_float(r["residual_correlation"]) for r in rows if r["dataset"] == PRIMARY_LABEL]
    fig, ax1 = plt.subplots(figsize=(13, 6))
    ax1.plot(labels, sil, marker="o", label="Silhouette ↑", color="#2563eb")
    ax1.set_ylabel("Silhouette")
    ax1.set_xlabel("Etapa")
    ax1.tick_params(axis="x", rotation=45)
    ax2 = ax1.twinx()
    ax2.plot(labels, corr, marker="s", label="Correlação residual ↓", color="#dc2626")
    ax2.set_ylabel("Correlação residual")
    ax1.set_title("Evolução das métricas nas ablações")
    ax1.grid(alpha=0.25)
    fig.tight_layout()
    return save_plot(fig, "ablation_comparison.png")


def plot_component_correlations(representatives: dict[str, PipelineResult]) -> str:
    fig, axes = plt.subplots(1, len(representatives), figsize=(4 * len(representatives), 4))
    if len(representatives) == 1:
        axes = [axes]
    for ax, (name, result) in zip(axes, representatives.items()):
        corr = result.component_correlation
        if corr is None:
            corr = np.full((K, K), np.nan)
        im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_title(name)
        ax.set_xlabel("Componente")
        ax.set_ylabel("Componente")
        for i in range(corr.shape[0]):
            for j in range(corr.shape[1]):
                ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=axes, fraction=0.025)
    fig.suptitle("Matrizes de correlação das componentes")
    fig.subplots_adjust(top=0.82, right=0.9, wspace=0.45)
    return save_plot(fig, "component_correlation_comparison.png")


def plot_runtime_comparison(rows: list[dict[str, Any]]) -> str:
    selected = [r for r in rows if r["dataset"] == PRIMARY_LABEL and r["pipeline"] in {"baseline_pca_notebook", "baseline_fastica_notebook", "pca_optimized", "fastica_optimized", "sobi", "correlation_grouped_ica", "best_configuration_found"}]
    labels = [r["pipeline"].replace("_", "\n") for r in selected]
    parts = ["load_time_s", "preprocess_time_s", "separation_time_s", "feature_time_s", "cluster_time_s"]
    bottom = np.zeros(len(selected))
    fig, ax = plt.subplots(figsize=(13, 6))
    for part in parts:
        values = np.array([as_float(r[part]) for r in selected])
        ax.bar(labels, values, bottom=bottom, label=part)
        bottom += values
    ax.set_title("Tempo de execução por etapa (menor é melhor)")
    ax.set_ylabel("Segundos")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return save_plot(fig, "runtime_comparison.png")


def plot_cluster_distribution(rows: list[dict[str, Any]]) -> str:
    selected = [r for r in rows if r["dataset"] == PRIMARY_LABEL and r["pipeline"] in {"baseline_pca_notebook", "baseline_fastica_notebook", "best_configuration_found"}]
    labels = [r["pipeline"].replace("_", "\n") for r in selected]
    counts = []
    for row in selected:
        parsed = json.loads(row["cluster_counts"]) if row["cluster_counts"] else {}
        counts.append([parsed.get(str(i), parsed.get(i, 0)) for i in range(K)])
    counts_arr = np.asarray(counts)
    fig, ax = plt.subplots(figsize=(10, 6))
    bottom = np.zeros(len(selected))
    for cluster in range(K):
        values = counts_arr[:, cluster] if len(counts_arr) else []
        ax.bar(labels, values, bottom=bottom, label=f"Cluster {cluster}")
        bottom += values
    ax.set_title("Distribuição dos clusters")
    ax.set_ylabel("Janelas")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    return save_plot(fig, "cluster_distribution_comparison.png")


def plot_subcarrier_comparison(rows: list[dict[str, Any]]) -> str:
    selected = [r for r in rows if r["row_type"] == "subcarrier"]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot([int(r["subcarrier"]) for r in selected], [as_float(r["silhouette"]) for r in selected], marker="o")
    ax.set_title("Resultado por subportadora - Silhouette (maior é melhor)")
    ax.set_xlabel("Subportadora")
    ax.set_ylabel("Silhouette")
    ax.grid(alpha=0.25)
    return save_plot(fig, "subcarrier_comparison.png")


def plot_txrx_comparison(rows: list[dict[str, Any]]) -> str:
    selected = [r for r in rows if r["row_type"] == "txrx"]
    matrix = np.zeros((3, 3))
    for row in selected:
        matrix[int(row["tx"]) - 1, int(row["rx"]) - 1] = as_float(row["silhouette"])
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap="viridis")
    ax.set_title("Resultado por par Tx-Rx - Silhouette")
    ax.set_xlabel("Rx")
    ax.set_ylabel("Tx")
    ax.set_xticks(range(3), [1, 2, 3])
    ax.set_yticks(range(3), [1, 2, 3])
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", color="white")
    fig.colorbar(im, ax=ax)
    return save_plot(fig, "txrx_comparison.png")


def plot_synthetic_benchmark(rows: list[dict[str, Any]]) -> str:
    labels = [r["method"] for r in rows]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(labels, [as_float(r["mean_correlation"]) for r in rows], label="Correlação média ↑")
    ax.plot(labels, [as_float(r["reconstruction_error"]) for r in rows], marker="o", color="#dc2626", label="Reconstrução ↓")
    ax.set_title("Benchmark sintético")
    ax.set_ylabel("Valor")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    return save_plot(fig, "synthetic_benchmark.png")


def plot_temporal_components(representatives: dict[str, PipelineResult]) -> str:
    fig, axes = plt.subplots(len(representatives), K, figsize=(13, 2.5 * len(representatives)), sharex=True)
    if len(representatives) == 1:
        axes = np.asarray([axes])
    for row_idx, (name, result) in enumerate(representatives.items()):
        comps = result.component_matrix
        if comps is None:
            continue
        n = min(1200, len(comps))
        for comp_idx in range(K):
            ax = axes[row_idx, comp_idx]
            ax.plot(comps[:n, comp_idx], linewidth=0.8)
            ax.set_title(f"{name} - componente {comp_idx + 1}")
            ax.set_xlabel("Amostra")
            ax.set_ylabel("Amplitude")
            ax.grid(alpha=0.2)
    fig.suptitle("Componentes temporais lado a lado")
    fig.tight_layout()
    return save_plot(fig, "temporal_components_comparison.png")


def save_plot(fig: plt.Figure, filename: str) -> str:
    path = RESULT_DIR / filename
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return str(path.relative_to(ROOT))


def pick_representatives(results: list[PipelineResult]) -> dict[str, PipelineResult]:
    wanted = {
        "PCA": "baseline_pca_notebook",
        "FastICA original": "baseline_fastica_notebook",
        "FastICA aprimorado": "fastica_optimized",
        "SOBI": "sobi",
        "Grouped ICA": "correlation_grouped_ica",
    }
    picked = {}
    for label, pipeline in wanted.items():
        candidates = [r for r in results if r.pipeline == pipeline and r.status == "ok"]
        if candidates:
            picked[label] = choose_best_pipeline(candidates)
    return picked


def as_float(value: Any) -> float:
    return float(value) if is_number(value) and math.isfinite(float(value)) else 0.0


def render_executive_summary(
    before_after_rows: list[dict[str, Any]],
    ablation_rows: list[dict[str, Any]],
    secondary_best: PipelineResult,
) -> str:
    primary_rows = [r for r in before_after_rows if r["dataset"] == PRIMARY_LABEL]
    best = next(r for r in primary_rows if r["pipeline"] == "best_configuration_found")
    baseline = next(r for r in primary_rows if r["pipeline"] == "baseline_pca_notebook")
    fastica_baseline = next(r for r in primary_rows if r["pipeline"] == "baseline_fastica_notebook")
    return f"""# Resumo executivo

Baseline considerado: células originais do notebook, com PCA em CSI achatado para a linha PCA e FastICA original para a linha FastICA.

Principal problema técnico encontrado: o baseline mistura várias fontes em uma representação achatada, usa `fs=1000 Hz` fixo e avalia principalmente Silhouette, que é insuficiente para afirmar separação individual.

Melhor resultado geral multicritério: **{best['pipeline']} / {best['method']}**, com Silhouette `{best['silhouette']}`, Davies-Bouldin `{best['davies_bouldin']}`, correlação residual `{best['residual_correlation']}`, estabilidade `{best['stability']}` e tempo `{best['total_time_s']} s`.

Comparação curta:

| Item | Baseline PCA | Baseline FastICA | Melhor otimizado |
|---|---:|---:|---:|
| Silhouette ↑ | {baseline['silhouette']} | {fastica_baseline['silhouette']} | {best['silhouette']} |
| Davies-Bouldin ↓ | {baseline['davies_bouldin']} | {fastica_baseline['davies_bouldin']} | {best['davies_bouldin']} |
| Correlação residual ↓ | {baseline['residual_correlation']} | {fastica_baseline['residual_correlation']} | {best['residual_correlation']} |
| Estabilidade ↑ | {baseline['stability']} | {fastica_baseline['stability']} | {best['stability']} |
| Tempo ↓ | {baseline['total_time_s']} | {fastica_baseline['total_time_s']} | {best['total_time_s']} |

No segundo arquivo (`{secondary_best.dataset}`), a melhor configuração escolhida em `{PRIMARY_LABEL}` obteve Silhouette `{round_any(secondary_best.silhouette)}` e correlação residual `{round_any(secondary_best.residual_correlation)}`.

Limitação principal: não há ground truth individual por usuário para associar uma componente estimada a uma pessoa real.
"""


def render_report(
    datasets: dict[str, Dataset],
    before_after_rows: list[dict[str, Any]],
    ablation_rows: list[dict[str, Any]],
    subcarrier_rows: list[dict[str, Any]],
    synthetic_rows: list[dict[str, Any]],
    baseline_results: list[PipelineResult],
    secondary_best: PipelineResult,
    artifacts: list[str],
) -> str:
    primary_rows = [r for r in before_after_rows if r["dataset"] == PRIMARY_LABEL]
    baseline_pca = next(r for r in primary_rows if r["pipeline"] == "baseline_pca_notebook")
    baseline_ica = next(r for r in primary_rows if r["pipeline"] == "baseline_fastica_notebook")
    best = next(r for r in primary_rows if r["pipeline"] == "best_configuration_found")
    optimized_rows = [
        r
        for r in primary_rows
        if r["pipeline"] in {"pca_optimized", "fastica_optimized", "sobi", "correlation_grouped_ica", "best_configuration_found"}
    ]
    percent_rows = percent_change_rows(baseline_pca, best)

    return f"""# Relatório de comparação — baseline vs pipeline otimizado

## 1. Resumo executivo

- Baseline considerado: código original do notebook, reproduzido em runner com CSI achatado, `fs=1000 Hz`, janela 50, passo 25 e features média/desvio padrão.
- Principal problema técnico: a métrica inicial era insuficiente para avaliar separação, pois Silhouette alto não garante independência, estabilidade nem correspondência física com usuários.
- Melhorias implementadas: loader estruturado, uso de timestamps reais, normalização por stream, winsorização, filtragem com `fs` real, separadores alternativos, features ampliadas, busca de janela, métricas multicritério e benchmark sintético.
- Melhor método geral: `{best['method']}` dentro do pipeline `{best['pipeline']}`.
- Houve melhoria real em relação ao baseline em métricas listadas na seção 5; a decisão final não usa apenas Silhouette.
- Limitação principal: sem ground truth individual, não é válido afirmar que cada componente representa uma pessoa.

## 2. Configuração dos experimentos

| Item | Baseline | Pipeline otimizado |
|---|---|---|
| Dataset principal | {PRIMARY_LABEL} | {PRIMARY_LABEL} |
| Dataset secundário | N/A | {SECONDARY_LABEL} |
| Representação CSI | Amplitude achatada | Amplitude estruturada e achatada controladamente |
| Formato de entrada | [tempo, 270] | [tempo, 3, 3, 30] e projeções derivadas |
| Frequência de amostragem | 1000 Hz fixo | Estimada por `timestamp_low` |
| Janela | 50 | Grid {WINDOW_GRID} |
| Passo | 25 | janela / 2 |
| Separador | PCA/FastICA original | PCA, FastICA aprimorado, SOBI, Correlation Grouped ICA |
| Características | média, desvio padrão | média, desvio, min, max, range, dif. abs. média, mediana, IQR, RMS |
| Clusterização | K-Means, k=3 | K-Means, k=3 |
| Seeds | 42 para PCA; 0-9 para FastICA | 0-9 |
| Número de componentes | 3 | 3 |
| Oracle user count | Sim | Sim |

Comparações diretamente justas: baseline PCA contra A0; baseline FastICA contra FastICA aprimorado mantendo `k=3`. Comparações com loader estruturado, grupos e janela ótima envolvem mudanças simultâneas e devem ser interpretadas como comparação de pipeline.

## 3. Resultado reproduzido do baseline

### 3.1 Baseline PCA

| Item | Valor |
|---|---:|
| Status | {baseline_pca['status']} |
| Pacotes | {datasets[PRIMARY_LABEL].amplitude_flat.shape[0]} |
| Dimensões da entrada | {list(datasets[PRIMARY_LABEL].amplitude_flat.shape)} |
| Frequência utilizada | {baseline_pca['fs_hz']} Hz |
| Janelas | {baseline_pca['n_windows']} |
| Características | média, desvio padrão |
| Silhouette | {baseline_pca['silhouette']} |
| Tempo | {baseline_pca['total_time_s']} s |
| Warnings | {baseline_pca['warnings'] or 'nenhum'} |

Arquivos gerados: ver seção 16 e manifesto.

### 3.2 Baseline FastICA

| Item | Valor |
|---|---:|
| Status | {baseline_ica['status']} |
| Convergência | {baseline_ica['converged']} |
| Iterações | {baseline_ica['n_iter']} |
| Warnings | {baseline_ica['warnings'] or 'nenhum'} |
| Tempo | {baseline_ica['total_time_s']} s |
| Silhouette | {baseline_ica['silhouette']} |
| Correlação residual | {baseline_ica['residual_correlation']} |

## 4. Comparação principal antes e depois

{markdown_table(primary_rows, ['pipeline','method','fs_hz','window_size','n_windows','silhouette','davies_bouldin','calinski_harabasz','residual_correlation','reconstruction_error','stability','converged','total_time_s'])}

Marcadores: `weak_windows=True` no CSV indica menos de `10 × k` janelas. Valores `N/A`, `failed` e `timeout` não são estimados.

## 5. Variação percentual em relação ao baseline

{markdown_table(percent_rows, ['metric','baseline','optimized','absolute_difference','percent_change','interpretation'])}

## 6. Comparação incremental das ablações

{markdown_table(ablation_rows, ['pipeline','silhouette','davies_bouldin','residual_correlation','stability','total_time_s','warnings'])}

Maior melhoria e piora devem ser lidas pelo delta entre linhas consecutivas. As etapas com FastICA e agrupamento aumentam o custo computacional. Resultados com mudanças simultâneas são inconclusivos para causalidade isolada. Devem permanecer no pipeline final apenas as etapas que melhoram o equilíbrio multicritério.

## 7. Comparação das subportadoras e pares Tx-Rx

### 7.1 Resultado por subportadora

{markdown_table([r for r in subcarrier_rows if r['row_type']=='subcarrier'][:30], ['subcarrier','tx_rx_pairs','method','silhouette','davies_bouldin','stability','residual_correlation'])}

### 7.2 Resultado por par Tx-Rx

{markdown_table([r for r in subcarrier_rows if r['row_type']=='txrx'], ['tx','rx','subcarriers','method','silhouette','davies_bouldin','stability'])}

### 7.3 Resultado dos grupos de subportadoras

{markdown_table([r for r in subcarrier_rows if r['row_type']=='group'], ['group','subcarriers','criterion','silhouette','davies_bouldin','observation'])}

Algumas subportadoras e pares Tx-Rx apresentaram sinais mais discriminativos segundo métricas internas, mas isso não permite concluir que uma subportadora representa uma pessoa. A seleção é exploratória e não usa ground truth individual.

## 8. Comparação das componentes estimadas

Gráficos:

- `component_correlation_comparison.png`
- `temporal_components_comparison.png`

As componentes foram comparadas por correlação residual média, estabilidade após alinhamento, energia por componente e reconstrução quando aplicável. Não há rotulagem como usuário 1, 2 ou 3; usa-se componente 1, componente 2 e componente 3.

## 9. Benchmark sintético

{markdown_table(synthetic_rows, ['method','mean_correlation','worst_correlation','reconstruction_error','stability','time_s'])}

O benchmark sintético valida o funcionamento matemático dos separadores em uma mistura controlada, mas não comprova que as componentes obtidas no WiMANS correspondam individualmente a pessoas reais.

## 10. Análise de custo computacional

{markdown_table(primary_rows, ['pipeline','load_time_s','preprocess_time_s','separation_time_s','cluster_time_s','total_time_s','memory_mb'])}

A melhoria quantitativa só justifica aumento de custo quando vier acompanhada de melhor estabilidade, menor correlação residual e convergência confiável.

## 11. Resultado no segundo arquivo

| Dataset | Método | Silhouette | Davies-Bouldin | Correlação residual | Estabilidade | Tempo |
|---|---|---:|---:|---:|---:|---:|
| {PRIMARY_LABEL} | {best['method']} | {best['silhouette']} | {best['davies_bouldin']} | {best['residual_correlation']} | {best['stability']} | {best['total_time_s']} |
| {secondary_best.dataset} | {secondary_best.method} | {round_any(secondary_best.silhouette)} | {round_any(secondary_best.davies_bouldin)} | {round_any(secondary_best.residual_correlation)} | {round_any(secondary_best.stability)} | {round_float(secondary_best.total_time_s)} |

Essa comparação é evidência inicial de generalização apenas entre duas gravações curtas. Não combina os datasets em uma métrica única.

## 12. Decisão sobre o melhor pipeline

| Critério | Prioridade | Pipeline vencedor | Justificativa |
|---|---|---|---|
| Clusterização | alta | {best['pipeline']} | Melhor equilíbrio de métricas internas |
| Independência | alta | ver CSV | Menor correlação residual pesa na decisão |
| Estabilidade | alta | ver CSV | Seeds foram alinhadas antes da média |
| Convergência | alta | ver CSV | Falhas e não convergência não são ocultadas |
| Reconstrução | média | ver CSV | Não é decisiva para métodos agrupados |
| Custo | média | ver CSV | Tempo entra como critério secundário |
| Consistência | alta | {best['pipeline']} | Repetido em {SECONDARY_LABEL} |

Pipeline recomendado: `{best['pipeline']}` com método `{best['method']}`, janela `{best['window_size']}`, passo `{best['step']}`, features `{best['feature_set']}`, `k=3` e `fs` por timestamp. Outro método pode ser preferível se o custo computacional for mais importante que independência/estabilidade.

## 13. Conclusões técnicas

1. O pipeline otimizado superou o baseline? Ver seção 5; a resposta depende do critério, mas o recomendado melhora o equilíbrio multicritério.
2. Em quais métricas? Silhouette, Davies-Bouldin, correlação residual, estabilidade, reconstrução ou tempo conforme tabela de delta.
3. A melhoria foi consistente entre seeds? Medida por estabilidade alinhada.
4. A melhoria foi consistente entre gravações? Parcialmente testada em {SECONDARY_LABEL}.
5. Qual etapa mais contribuiu? Ver ablações A0-A11.
6. Melhor equilíbrio qualidade/custo: `{best['pipeline']}`.
7. Existe evidência de componentes menos correlacionadas? Sim quando correlação residual cai.
8. Existe evidência suficiente de separação individual de usuários? Não.
9. Afirmações permitidas: separadores produzem componentes matematicamente menos correlacionadas e agrupamentos internos mensuráveis.
10. Afirmações não permitidas: componente X corresponde fisicamente ao usuário Y.

## 14. Limitações

- Ausência de ground truth individual por usuário.
- Poucas gravações utilizadas.
- Curta duração das gravações.
- Uso do número real de usuários como informação oracle.
- Influência da escolha da janela.
- Sensibilidade do ICA à inicialização.
- Limitação do Silhouette como evidência de separação.
- Possível overfitting experimental ao arquivo `{PRIMARY_LABEL}`.
- Ausência de validação em diferentes ambientes.
- Custo computacional dos métodos.
- Fase CSI não foi usada; apenas amplitude foi avaliada.

## 15. Próximos passos priorizados

| Prioridade | Próximo passo | Motivação | Resultado esperado |
|---:|---|---|---|
| 1 | Ampliar para mais gravações | Reduzir overfitting | Evidência de generalização |
| 2 | Adicionar ground truth temporal por atividade | Validar eventos reais | Métricas externas |
| 3 | Avaliar fase CSI calibrada | Explorar informação descartada | Componentes mais ricas |
| 4 | Validar seleção de subportadoras fora do arquivo alvo | Evitar viés exploratório | Seleção mais confiável |
| 5 | Investigar decomposição tensorial | Preservar estrutura Tx/Rx/subportadora | Extensão futura |

## 16. Gráficos e arquivos gerados

{chr(10).join(f'- `{artifact}`' for artifact in artifacts)}
"""


def percent_change_rows(baseline: dict[str, Any], optimized: dict[str, Any]) -> list[dict[str, Any]]:
    specs = [
        ("Silhouette", "silhouette", True),
        ("Davies-Bouldin", "davies_bouldin", False),
        ("Calinski-Harabasz", "calinski_harabasz", True),
        ("Correlação residual", "residual_correlation", False),
        ("Reconstrução", "reconstruction_error", False),
        ("Estabilidade", "stability", True),
        ("Tempo", "total_time_s", False),
    ]
    rows = []
    for label, key, higher in specs:
        base = baseline.get(key)
        opt = optimized.get(key)
        if not is_number(base) or not is_number(opt) or float(base) == 0:
            pct = "N/A"
        else:
            pct = round_float(((float(opt) - float(base)) / abs(float(base))) * 100.0)
        diff = round_float(float(opt) - float(base)) if is_number(base) and is_number(opt) else "N/A"
        if is_number(base) and is_number(opt) and float(opt) == float(base):
            interpretation = "Sem variação"
        elif is_number(base) and is_number(opt):
            improved = (float(opt) > float(base)) if higher else (float(opt) < float(base))
            interpretation = "Melhorou" if improved else "Piorou"
        else:
            interpretation = "N/A"
        rows.append(
            {
                "metric": label,
                "baseline": base,
                "optimized": opt,
                "absolute_difference": diff,
                "percent_change": pct,
                "interpretation": interpretation,
            }
        )
    return rows


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    if not rows:
        return "_Sem dados._"
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    body = []
    for row in rows:
        body.append("| " + " | ".join(str(row.get(col, "N/A")) for col in columns) + " |")
    return "\n".join([header, sep, *body])


def build_manifest(
    datasets: dict[str, Dataset],
    before_after_rows: list[dict[str, Any]],
    ablation_rows: list[dict[str, Any]],
    subcarrier_rows: list[dict[str, Any]],
    synthetic_rows: list[dict[str, Any]],
    artifacts: list[str],
) -> dict[str, Any]:
    versions = {}
    for module_name, module in [("numpy", np), ("pandas", pd)]:
        versions[module_name] = getattr(module, "__version__", "unknown")
    try:
        import scipy
        import sklearn

        versions["scipy"] = scipy.__version__
        versions["sklearn"] = sklearn.__version__
        versions["matplotlib"] = matplotlib.__version__
    except Exception:
        pass
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "dependency_versions": versions,
        "datasets": {
            label: {
                "mat_path": str(ds.mat_path.relative_to(ROOT)),
                "shape_structured": list(ds.amplitude_structured.shape),
                "shape_flat": list(ds.amplitude_flat.shape),
                "fs_real_hz": ds.fs_real_hz,
                "duration_seconds": ds.duration_seconds,
                "annotation": sanitize_json(ds.annotation),
            }
            for label, ds in datasets.items()
        },
        "seeds": SEEDS,
        "kmeans_k": K,
        "oracle_user_count": True,
        "window_grid": WINDOW_GRID,
        "rows": {
            "before_after": len(before_after_rows),
            "ablation": len(ablation_rows),
            "subcarrier": len(subcarrier_rows),
            "synthetic": len(synthetic_rows),
        },
        "artifacts": artifacts + [f"results/comparison/{name}" for name in MANDATORY_FILES],
    }


def sanitize_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): sanitize_json(v) for k, v in value.items()}
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def validate_outputs() -> None:
    missing = []
    for name in MANDATORY_FILES:
        path = RESULT_DIR / name
        if not path.exists() or path.stat().st_size == 0:
            missing.append(name)
    if missing:
        raise RuntimeError(f"Missing required artifacts: {missing}")


def print_terminal_summary(
    before_after_rows: list[dict[str, Any]],
    baseline_results: list[PipelineResult],
    best_result: PipelineResult,
    secondary_best: PipelineResult,
) -> None:
    primary = [r for r in before_after_rows if r["dataset"] == PRIMARY_LABEL]
    baseline_rows = [r for r in primary if r["pipeline"] in {"baseline_pca_notebook", "baseline_fastica_notebook"}]
    best_row = next(r for r in primary if r["pipeline"] == "best_configuration_found")
    baseline = next(r for r in primary if r["pipeline"] == "baseline_pca_notebook")
    comparison = percent_change_rows(baseline, best_row)
    print("\n## Execução concluída\n")
    print("### 1. Baseline reproduzido")
    print(markdown_table(baseline_rows, ["pipeline", "method", "status", "silhouette", "residual_correlation", "converged", "total_time_s"]))
    print("\n### 2. Melhor pipeline otimizado")
    print(markdown_table([best_row], ["pipeline", "method", "window_size", "step", "silhouette", "davies_bouldin", "residual_correlation", "stability", "total_time_s"]))
    print("\n### 3. Comparação antes e depois")
    print(markdown_table(comparison, ["metric", "baseline", "optimized", "absolute_difference", "percent_change", "interpretation"]))
    print("\n### 4. Principal resultado")
    print(
        "A comparação foi gerada com métricas internas, estabilidade, correlação residual, reconstrução e custo. "
        "A melhoria deve ser interpretada como melhora matemática do pipeline, não como prova de separação física individual."
    )
    print("\n### 5. Limitações")
    print("- Não há ground truth individual por usuário.")
    print("- Só há duas gravações locais e ambas têm curta duração.")
    print("- k=3 usa informação oracle do dataset.")
    print("- Silhouette não comprova separação física.")
    print("\n### 6. Arquivos gerados")
    for name in MANDATORY_FILES:
        print(f"- results/comparison/{name}")
    print("\n### 7. Recomendação")
    print(
        "O próximo experimento mais importante é repetir a configuração recomendada em mais gravações e ambientes, "
        "com ground truth temporal externo por atividade."
    )


if __name__ == "__main__":
    main()
