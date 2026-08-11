from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.signal import detrend, sosfiltfilt, butter, welch
from scipy.fft import dct
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    homogeneity_completeness_v_measure,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import Normalizer, RobustScaler


ACTIVITY_ORDER = (
    "nothing", "walk", "rotation", "jump", "wave", "lie_down",
    "pick_up", "sit_down", "stand_up",
)
MOTION_BANDS_HZ = (
    (0.3, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 8.0),
    (8.0, 15.0), (15.0, 30.0), (30.0, 60.0),
)
BENCHMARK_SEED = 20260722


@dataclass(frozen=True)
class BenchmarkMethod:
    name: str
    prefixes: tuple[str, ...]
    pca_components: int | None
    whiten: bool = False
    unit_norm: bool = False


@dataclass(frozen=True)
class FittedRepresentation:
    scaler: RobustScaler
    pca: PCA | None
    normalizer: Normalizer | None
    column_indices: np.ndarray

    def transform(self, features: np.ndarray) -> np.ndarray:
        values = self.scaler.transform(features[:, self.column_indices])
        if self.pca is not None:
            values = self.pca.transform(values)
        if self.normalizer is not None:
            values = self.normalizer.transform(values)
        return values


METHODS = (
    BenchmarkMethod("amplitude_statistics", ("stat_", "correlation_"), 8),
    BenchmarkMethod(
        "motion_spectrum", ("spectrum_", "spectral_", "correlation_"), 12
    ),
    BenchmarkMethod("motion_signature", tuple(), 12),
    BenchmarkMethod("motion_signature_whitened", tuple(), 12, whiten=True),
    BenchmarkMethod("motion_signature_cosine", tuple(), 12, unit_norm=True),
    BenchmarkMethod("temporal_profile", ("profile_", "stat_"), 12),
    BenchmarkMethod("temporal_profile_cosine", ("profile_", "stat_"), 12, unit_norm=True),
)


def _quantiles(values: np.ndarray) -> np.ndarray:
    return np.quantile(values, (0.10, 0.25, 0.50, 0.75, 0.90), axis=0)


def _bandpower(values: np.ndarray, fs_hz: float) -> tuple[np.ndarray, np.ndarray]:
    frequencies, power = welch(
        values,
        fs=fs_hz,
        axis=0,
        nperseg=min(512, len(values)),
        noverlap=min(256, max(0, len(values) // 2 - 1)),
        detrend="constant",
        scaling="density",
    )
    bands: list[np.ndarray] = []
    for low, high in MOTION_BANDS_HZ:
        mask = (frequencies >= low) & (frequencies < high)
        if not mask.any():
            bands.append(np.zeros(values.shape[1], dtype=float))
        else:
            bands.append(np.trapezoid(power[mask], frequencies[mask], axis=0))
    return np.stack(bands, axis=1), power[(frequencies >= 0.3) & (frequencies < 60.0)]


def extract_motion_signature(amplitudes: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
    """Create a permutation-resistant temporal/spectral signature from one CSI sample.

    This function receives only an amplitude array. It has no annotation or activity
    parameter, which keeps feature construction structurally label-blind.
    """
    array = np.asarray(amplitudes, dtype=np.float64)
    if array.ndim != 4 or array.shape[1:] != (3, 3, 30):
        raise ValueError(f"Expected CSI amplitude shape (time, 3, 3, 30); got {array.shape}")
    if len(array) < 256:
        raise ValueError("CSI sample is too short for the benchmark spectrum")
    array[~np.isfinite(array)] = np.nan
    positive = np.where(array > 0, array, np.nan)
    fill = np.nanmedian(positive, axis=0)
    fallback = float(np.nanmedian(positive))
    fill = np.where(np.isfinite(fill), fill, fallback)
    array = np.where(np.isfinite(array) & (array > 0), array, fill[None, ...])
    log_amplitude = np.log1p(array).reshape(len(array), -1)
    relative = detrend(log_amplitude, axis=0, type="linear")
    median = np.median(relative, axis=0)
    mad = np.median(np.abs(relative - median), axis=0)
    clip = np.maximum(6.0 * mad, 1e-6)
    relative = np.clip(relative, -clip, clip)

    fs_hz = len(relative) / 3.0
    cutoff = min(60.0, 0.45 * fs_hz)
    sos = butter(4, cutoff, btype="lowpass", fs=fs_hz, output="sos")
    filtered = sosfiltfilt(sos, relative, axis=0)
    link_signals = np.median(filtered.reshape(len(filtered), 9, 30), axis=2)

    features: list[float] = []
    names: list[str] = []

    statistics = {
        "std": np.std(filtered, axis=0),
        "diff1_rms": np.sqrt(np.mean(np.diff(filtered, axis=0) ** 2, axis=0)),
        "diff2_rms": np.sqrt(np.mean(np.diff(filtered, n=2, axis=0) ** 2, axis=0)),
        "range": np.ptp(filtered, axis=0),
    }
    for statistic_name, values in statistics.items():
        for quantile_index, value in enumerate(_quantiles(values)):
            features.append(float(value))
            names.append(f"stat_{statistic_name}_q{quantile_index}")

    channel_bands, _ = _bandpower(filtered, fs_hz)
    channel_log_bands = np.log10(channel_bands + 1e-12)
    for band_index in range(len(MOTION_BANDS_HZ)):
        for quantile_index, value in enumerate(_quantiles(channel_log_bands[:, band_index])):
            features.append(float(value))
            names.append(f"spectrum_global_b{band_index}_q{quantile_index}")

    link_bands, link_full_power = _bandpower(link_signals, fs_hz)
    link_total = np.sum(link_bands, axis=1)
    link_shape = link_bands / np.maximum(link_total[:, None], 1e-15)
    order = np.argsort(-link_total, kind="stable")
    for rank, link_index in enumerate(order):
        features.append(float(np.log10(link_total[link_index] + 1e-12)))
        names.append(f"spectrum_link_rank{rank}_total")
        for band_index, value in enumerate(link_shape[link_index]):
            features.append(float(value))
            names.append(f"spectral_shape_rank{rank}_b{band_index}")

    full_power = np.maximum(link_full_power, 1e-15)
    normalized_power = full_power / np.sum(full_power, axis=0, keepdims=True)
    entropy = -np.sum(normalized_power * np.log(normalized_power), axis=0)
    for quantile_index, value in enumerate(_quantiles(entropy)):
        features.append(float(value))
        names.append(f"spectral_entropy_q{quantile_index}")

    envelope = link_signals**2
    segments = np.array_split(envelope, 12, axis=0)
    segment_energy = np.stack([np.mean(segment, axis=0) for segment in segments], axis=0)
    segment_energy /= np.maximum(np.mean(segment_energy, axis=0, keepdims=True), 1e-15)
    for segment_index, values in enumerate(segment_energy):
        for quantile_index, value in enumerate(np.quantile(values, (0.25, 0.5, 0.75))):
            features.append(float(value))
            names.append(f"temporal_segment{segment_index}_q{quantile_index}")

    absolute = np.abs(filtered)
    derivative = np.abs(np.diff(filtered, axis=0, prepend=filtered[[0]]))
    profiles = np.column_stack([
        np.quantile(absolute, 0.50, axis=1),
        np.quantile(absolute, 0.75, axis=1),
        np.quantile(absolute, 0.90, axis=1),
        np.quantile(derivative, 0.50, axis=1),
        np.quantile(derivative, 0.75, axis=1),
        np.quantile(derivative, 0.90, axis=1),
    ])
    old_grid = np.linspace(0.0, 1.0, len(profiles))
    new_grid = np.linspace(0.0, 1.0, 128)
    resampled = np.column_stack([
        np.interp(new_grid, old_grid, profiles[:, index])
        for index in range(profiles.shape[1])
    ])
    resampled /= np.maximum(np.sqrt(np.mean(resampled**2, axis=0, keepdims=True)), 1e-12)
    coefficients = dct(resampled, type=2, axis=0, norm="ortho")[1:33]
    for profile_index in range(resampled.shape[1]):
        for coefficient_index, value in enumerate(coefficients[:, profile_index]):
            features.append(float(value))
            names.append(f"profile_dct_p{profile_index}_c{coefficient_index}")
        centered_profile = resampled[:, profile_index] - np.mean(resampled[:, profile_index])
        autocorrelation = np.correlate(centered_profile, centered_profile, mode="full")[127:]
        autocorrelation /= max(float(autocorrelation[0]), 1e-12)
        for lag_index, value in enumerate(autocorrelation[1:33], start=1):
            features.append(float(value))
            names.append(f"profile_acf_p{profile_index}_l{lag_index}")

    correlation = np.corrcoef(link_signals, rowvar=False)
    correlation = np.nan_to_num(correlation, nan=0.0, posinf=0.0, neginf=0.0)
    eigenvalues = np.sort(np.linalg.eigvalsh(correlation))[::-1]
    eigenvalues /= np.maximum(np.sum(np.abs(eigenvalues)), 1e-15)
    for index, value in enumerate(eigenvalues):
        features.append(float(value))
        names.append(f"correlation_eigenvalue_{index}")

    vector = np.asarray(features, dtype=np.float64)
    if not np.isfinite(vector).all():
        raise ValueError("Motion signature contains non-finite values")
    return vector, tuple(names)


def fit_representation(
    features: np.ndarray, feature_names: Sequence[str], method: BenchmarkMethod
) -> tuple[np.ndarray, FittedRepresentation]:
    values = np.asarray(features, dtype=float)
    if method.prefixes:
        indices = np.asarray(
            [index for index, name in enumerate(feature_names) if name.startswith(method.prefixes)],
            dtype=int,
        )
    else:
        indices = np.arange(values.shape[1], dtype=int)
    if len(indices) == 0:
        raise ValueError(f"Method {method.name} selected no feature columns")
    scaler = RobustScaler(quantile_range=(10.0, 90.0)).fit(values[:, indices])
    transformed = scaler.transform(values[:, indices])
    pca: PCA | None = None
    if method.pca_components is not None:
        components = min(method.pca_components, transformed.shape[0] - 1, transformed.shape[1])
        pca = PCA(
            n_components=components,
            whiten=method.whiten,
            svd_solver="full",
            random_state=BENCHMARK_SEED,
        ).fit(transformed)
        transformed = pca.transform(transformed)
    normalizer: Normalizer | None = None
    if method.unit_norm:
        normalizer = Normalizer().fit(transformed)
        transformed = normalizer.transform(transformed)
    fitted = FittedRepresentation(scaler, pca, normalizer, indices)
    return transformed, fitted


def cluster_unlabeled(features: np.ndarray, clusters: int = 9, seed: int = BENCHMARK_SEED) -> np.ndarray:
    """Cluster feature rows without accepting or accessing labels."""
    values = np.asarray(features, dtype=float)
    if values.ndim != 2 or len(values) < clusters:
        raise ValueError("features must be a 2D array with at least one row per cluster")
    return KMeans(n_clusters=clusters, n_init=100, random_state=seed).fit_predict(values)


def seed_stability(features: np.ndarray, clusters: int = 9, runs: int = 20) -> float:
    assignments = [
        KMeans(n_clusters=clusters, n_init=1, random_state=BENCHMARK_SEED + run).fit_predict(features)
        for run in range(runs)
    ]
    pairwise = [
        adjusted_rand_score(assignments[left], assignments[right])
        for left in range(runs) for right in range(left + 1, runs)
    ]
    return float(np.median(pairwise))


def _hungarian_accuracy(labels: Sequence[str], clusters: np.ndarray) -> tuple[float, dict[int, str]]:
    label_values = np.asarray(labels, dtype=object)
    unique_labels = sorted(np.unique(label_values).tolist())
    unique_clusters = sorted(np.unique(clusters).tolist())
    counts = np.zeros((len(unique_clusters), len(unique_labels)), dtype=int)
    for row, cluster in enumerate(unique_clusters):
        for column, label in enumerate(unique_labels):
            counts[row, column] = int(np.sum((clusters == cluster) & (label_values == label)))
    rows, columns = linear_sum_assignment(-counts)
    mapping = {unique_clusters[row]: unique_labels[column] for row, column in zip(rows, columns)}
    predictions = np.asarray([mapping.get(int(cluster), "") for cluster in clusters], dtype=object)
    return float(np.mean(predictions == label_values)), mapping


def score_clusters(
    labels: Sequence[str], clusters: np.ndarray, transformed: np.ndarray,
    permutations: int = 999, seed: int = BENCHMARK_SEED,
) -> dict[str, Any]:
    """Post-hoc evaluation; this is the only function that needs activity labels."""
    label_values = np.asarray(labels, dtype=object)
    ari = float(adjusted_rand_score(label_values, clusters))
    ami = float(adjusted_mutual_info_score(label_values, clusters))
    nmi = float(normalized_mutual_info_score(label_values, clusters))
    homogeneity, completeness, v_measure = homogeneity_completeness_v_measure(label_values, clusters)
    accuracy, mapping = _hungarian_accuracy(label_values, clusters)
    silhouette = float(silhouette_score(transformed, clusters)) if len(np.unique(clusters)) > 1 else math.nan
    rng = np.random.default_rng(seed)
    null = np.asarray([
        adjusted_rand_score(rng.permutation(label_values), clusters)
        for _ in range(permutations)
    ])
    p_value = float((1 + np.sum(null >= ari)) / (permutations + 1))
    return {
        "adjusted_rand_index": ari,
        "adjusted_mutual_information": ami,
        "normalized_mutual_information": nmi,
        "homogeneity": float(homogeneity),
        "completeness": float(completeness),
        "v_measure": float(v_measure),
        "hungarian_accuracy": accuracy,
        "silhouette": silhouette,
        "permutation_p_value": p_value,
        "cluster_mapping": mapping,
    }


def coral_align_to_source(source: np.ndarray, target: np.ndarray, ridge: float = 1e-4) -> np.ndarray:
    """Align an unlabeled target batch to source second-order statistics."""
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    dimensions = source.shape[1]
    source_cov = np.cov(source, rowvar=False) + ridge * np.eye(dimensions)
    target_cov = np.cov(target, rowvar=False) + ridge * np.eye(dimensions)

    def matrix_power(matrix: np.ndarray, power: float) -> np.ndarray:
        values, vectors = np.linalg.eigh(matrix)
        return (vectors * np.maximum(values, ridge) ** power) @ vectors.T

    centered = target - np.mean(target, axis=0, keepdims=True)
    return (
        centered @ matrix_power(target_cov, -0.5) @ matrix_power(source_cov, 0.5)
        + np.mean(source, axis=0, keepdims=True)
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _domain_name(environment: str, wifi_band: float) -> str:
    return f"{environment}_{float(wifi_band):.1f}ghz"


def _render_report(
    chosen: BenchmarkMethod, candidate_rows: Sequence[dict[str, Any]],
    domain_rows: Sequence[dict[str, Any]], transfer_rows: Sequence[dict[str, Any]],
    summary: dict[str, Any],
) -> str:
    lines = [
        "# Label-Free Multi-Recording WiMANS Activity Discovery", "",
        f"**Primary result: {'SUCCESS' if summary['success'] else 'LIMITED EVIDENCE'}**", "",
        "The benchmark contains three simultaneous users performing the same activity. "
        "Activity annotations define and score the evaluation population but never enter "
        "feature extraction, scaling, PCA, CORAL alignment, or K-Means fitting.", "",
        "## Frozen benchmark", "",
        f"- recordings: {summary['recordings']} (balanced across nine activities)",
        f"- participant groups: {summary['groups']}",
        "- domains: three rooms x two Wi-Fi bands",
        "- development domain: classroom, 2.4 GHz",
        "- held domains: the other five room/band combinations",
        "- K-Means k=9 is the declared WiMANS activity ontology, not inferred sample labels",
        f"- label-free selected primary representation: `{chosen.name}`", "",
        "## Development selection", "",
        "| Method | Silhouette | Seed stability | Label-free score | Post-hoc ARI |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in candidate_rows:
        lines.append(
            f"| {row['method']} | {row['silhouette']:.3f} | {row['seed_stability']:.3f} | "
            f"{row['selection_score']:.3f} | {row['adjusted_rand_index']:.3f} |"
        )
    lines.extend(["", "## Independent per-domain discovery", "",
                  "| Domain | Role | ARI | NMI | Recovery accuracy | p | Stability |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for row in domain_rows:
        lines.append(
            f"| {row['domain']} | {row['role']} | {row['adjusted_rand_index']:.3f} | "
            f"{row['normalized_mutual_information']:.3f} | {row['hungarian_accuracy']:.3f} | "
            f"{row['permutation_p_value']:.4f} | {row['seed_stability']:.3f} |"
        )
    lines.extend(["", "## Cross-domain transfer from classroom 2.4 GHz", "",
                  "| Target | Alignment | ARI | Recovery accuracy |",
                  "|---|---|---:|---:|"])
    for row in transfer_rows:
        lines.append(
            f"| {row['target_domain']} | {row['alignment']} | "
            f"{row['adjusted_rand_index']:.3f} | {row['mapped_accuracy']:.3f} |"
        )
    lines.extend([
        "", "## Claim boundary", "",
        "A successful result demonstrates label-free discovery of shared multi-person activity "
        "patterns across recordings. It does not demonstrate separation of different activities "
        "performed simultaneously by individual people, nor component-to-person identity.", "",
    ])
    return "\n".join(lines)


def run_unsupervised_benchmark(
    subset_dir: Path, output_dir: Path, permutations: int = 999,
) -> dict[str, Path]:
    subset_dir = subset_dir.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(subset_dir / "benchmark_selection.csv")
    manifest["domain"] = [
        _domain_name(environment, band)
        for environment, band in zip(manifest["environment"], manifest["wifi_band"])
    ]
    vectors: list[np.ndarray] = []
    names: tuple[str, ...] | None = None
    provenance: list[dict[str, Any]] = []
    for row in manifest.itertuples(index=False):
        path = subset_dir / row.relative_path
        vector, current_names = extract_motion_signature(np.load(path, allow_pickle=False))
        if names is None:
            names = current_names
        elif names != current_names:
            raise ValueError("Feature names changed between recordings")
        vectors.append(vector)
        provenance.append({"label": row.label, "sha256": _sha256(path), "shape": list(np.load(path, mmap_mode="r").shape)})
    assert names is not None
    features = np.vstack(vectors)
    np.savez_compressed(
        output_dir / "unlabeled_feature_matrix.npz",
        labels=manifest["label"].to_numpy(dtype=str), features=features,
        feature_names=np.asarray(names, dtype=str),
    )
    pd.DataFrame(provenance).to_csv(output_dir / "input_provenance.csv", index=False, lineterminator="\n")

    development_domain = "classroom_2.4ghz"
    development_mask = manifest["domain"].to_numpy() == development_domain
    candidate_rows: list[dict[str, Any]] = []
    fitted_candidates: dict[str, tuple[np.ndarray, FittedRepresentation]] = {}
    for method in METHODS:
        transformed, fitted = fit_representation(features[development_mask], names, method)
        clusters = cluster_unlabeled(transformed)
        stability = seed_stability(transformed)
        silhouette = float(silhouette_score(transformed, clusters))
        selection_score = max(0.0, silhouette) * math.sqrt(max(0.0, stability))
        score = score_clusters(
            manifest.loc[development_mask, "activity"], clusters, transformed,
            permutations=permutations, seed=BENCHMARK_SEED,
        )
        candidate_rows.append({
            "method": method.name, "silhouette": silhouette,
            "seed_stability": stability, "selection_score": selection_score,
            **{key: value for key, value in score.items() if key != "cluster_mapping"},
        })
        fitted_candidates[method.name] = (transformed, fitted)
    chosen_row = max(candidate_rows, key=lambda row: (row["selection_score"], row["method"]))
    chosen = next(method for method in METHODS if method.name == chosen_row["method"])

    domain_rows: list[dict[str, Any]] = []
    assignments: list[dict[str, Any]] = []
    for domain in sorted(manifest["domain"].unique()):
        mask = manifest["domain"].to_numpy() == domain
        transformed, _ = fit_representation(features[mask], names, chosen)
        clusters = cluster_unlabeled(transformed)
        score = score_clusters(
            manifest.loc[mask, "activity"], clusters, transformed,
            permutations=permutations, seed=BENCHMARK_SEED + len(domain_rows),
        )
        row = {
            "domain": domain,
            "role": "development" if domain == development_domain else "held_out",
            "method": chosen.name,
            "seed_stability": seed_stability(transformed),
            **{key: value for key, value in score.items() if key != "cluster_mapping"},
        }
        domain_rows.append(row)
        for label, activity, cluster in zip(
            manifest.loc[mask, "label"], manifest.loc[mask, "activity"], clusters
        ):
            assignments.append({
                "label": label, "domain": domain, "activity_evaluation_only": activity,
                "cluster": int(cluster),
            })

    source_features, source_representation = fitted_candidates[chosen.name]
    source_clusters = cluster_unlabeled(source_features)
    _, source_mapping = _hungarian_accuracy(
        manifest.loc[development_mask, "activity"], source_clusters
    )
    source_model = KMeans(n_clusters=9, n_init=100, random_state=BENCHMARK_SEED).fit(source_features)
    transfer_rows: list[dict[str, Any]] = []
    for domain in sorted(set(manifest["domain"]) - {development_domain}):
        target_mask = manifest["domain"].to_numpy() == domain
        target = source_representation.transform(features[target_mask])
        for alignment, values in (
            ("none", target),
            ("coral_unlabeled", coral_align_to_source(source_features, target)),
        ):
            predicted = source_model.predict(values)
            labels = manifest.loc[target_mask, "activity"].to_numpy(dtype=object)
            mapped = np.asarray([source_mapping.get(int(value), "") for value in predicted], dtype=object)
            transfer_rows.append({
                "target_domain": domain, "alignment": alignment,
                "adjusted_rand_index": float(adjusted_rand_score(labels, predicted)),
                "normalized_mutual_information": float(normalized_mutual_info_score(labels, predicted)),
                "mapped_accuracy": float(np.mean(mapped == labels)),
            })

    held = [row for row in domain_rows if row["role"] == "held_out"]
    held_aris = np.asarray([row["adjusted_rand_index"] for row in held])
    held_accuracies = np.asarray([row["hungarian_accuracy"] for row in held])
    rng = np.random.default_rng(BENCHMARK_SEED)
    bootstrap_medians = np.asarray([
        np.median(rng.choice(held_aris, len(held_aris), replace=True)) for _ in range(1999)
    ])
    summary = {
        "recordings": int(len(manifest)), "groups": int(manifest["group"].nunique()),
        "domains": int(manifest["domain"].nunique()), "activities": int(manifest["activity"].nunique()),
        "chosen_method": chosen.name,
        "held_median_ari": float(np.median(held_aris)),
        "held_minimum_ari": float(np.min(held_aris)),
        "held_median_hungarian_accuracy": float(np.median(held_accuracies)),
        "held_ari_bootstrap_ci_95": [
            float(np.quantile(bootstrap_medians, 0.025)),
            float(np.quantile(bootstrap_medians, 0.975)),
        ],
        "criteria": {
            "held_median_ari_at_least_0_30": bool(np.median(held_aris) >= 0.30),
            "held_minimum_ari_above_zero": bool(np.min(held_aris) > 0.0),
            "held_median_accuracy_at_least_0_50": bool(np.median(held_accuracies) >= 0.50),
            "all_held_permutation_p_below_0_05": bool(all(row["permutation_p_value"] < 0.05 for row in held)),
        },
    }
    summary["success"] = all(summary["criteria"].values())

    pd.DataFrame(candidate_rows).to_csv(output_dir / "development_method_selection.csv", index=False, lineterminator="\n")
    pd.DataFrame(domain_rows).to_csv(output_dir / "domain_clustering_results.csv", index=False, lineterminator="\n")
    pd.DataFrame(transfer_rows).to_csv(output_dir / "cross_domain_transfer.csv", index=False, lineterminator="\n")
    pd.DataFrame(assignments).to_csv(output_dir / "cluster_assignments.csv", index=False, lineterminator="\n")
    _write_json(output_dir / "benchmark_summary.json", summary)
    _write_json(output_dir / "benchmark_config.json", {
        "seed": BENCHMARK_SEED, "methods": [asdict(method) for method in METHODS],
        "development_domain": development_domain, "permutations": permutations,
        "selection_rule": "maximize silhouette * sqrt(seed stability), using no activity labels",
        "activity_labels_used_during_fitting": False,
    })
    _write_json(output_dir / "input_provenance.json", provenance)
    report = _render_report(chosen, candidate_rows, domain_rows, transfer_rows, summary)
    report_path = output_dir / "unsupervised_benchmark_report.md"
    report_path.write_text(report, encoding="utf-8", newline="\n")
    return {
        "summary": output_dir / "benchmark_summary.json",
        "report": report_path,
        "domain_results": output_dir / "domain_clustering_results.csv",
        "transfer_results": output_dir / "cross_domain_transfer.csv",
    }
