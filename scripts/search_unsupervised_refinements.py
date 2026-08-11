from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap, TSNE, trustworthiness
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import Normalizer, RobustScaler


SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wimans_pipeline.unsupervised_benchmark import BENCHMARK_SEED, score_clusters


FEATURE_VIEWS: dict[str, tuple[str, ...]] = {
    "frozen": ("stat_", "spectrum_", "spectral_", "temporal_", "correlation_"),
    "statistics": ("stat_", "correlation_"),
    "spectral": ("spectrum_", "spectral_", "correlation_"),
    "temporal": ("stat_", "temporal_", "correlation_"),
    "motion": ("spectrum_", "spectral_", "temporal_", "correlation_"),
    "all": (),
}


@dataclass(frozen=True)
class Candidate:
    family: str
    view: str
    pca_components: int
    parameter: float
    metric: str = "euclidean"
    unit_norm: bool = False

    @property
    def name(self) -> str:
        return (
            f"{self.family}__{self.view}__pca{self.pca_components}__"
            f"parameter{self.parameter:g}__{self.metric}__norm{int(self.unit_norm)}"
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _select_columns(feature_names: np.ndarray, view: str) -> np.ndarray:
    prefixes = FEATURE_VIEWS[view]
    if not prefixes:
        return np.arange(len(feature_names), dtype=int)
    return np.asarray(
        [index for index, name in enumerate(feature_names) if str(name).startswith(prefixes)],
        dtype=int,
    )


def _linear_representation(
    features: np.ndarray,
    feature_names: np.ndarray,
    candidate: Candidate,
) -> np.ndarray:
    columns = _select_columns(feature_names, candidate.view)
    values = RobustScaler(quantile_range=(10.0, 90.0)).fit_transform(features[:, columns])
    components = min(candidate.pca_components, len(values) - 1, values.shape[1])
    values = PCA(
        n_components=components,
        svd_solver="full",
        random_state=BENCHMARK_SEED,
    ).fit_transform(values)
    if candidate.unit_norm:
        values = Normalizer().fit_transform(values)
    return values


def _locally_scaled_affinity(values: np.ndarray, neighbors: int) -> np.ndarray:
    distances = squareform(pdist(values, metric="euclidean"))
    n = len(values)
    k = min(max(2, neighbors), n - 1)
    order = np.argsort(distances, axis=1, kind="stable")
    local_scale = distances[np.arange(n), order[:, k]]
    positive = local_scale[local_scale > 0]
    fallback = float(np.median(positive)) if len(positive) else 1.0
    local_scale = np.maximum(local_scale, fallback * 1e-6)
    denominator = np.maximum(local_scale[:, None] * local_scale[None, :], 1e-15)
    affinity = np.exp(-(distances**2) / denominator)
    mask = np.zeros((n, n), dtype=bool)
    for row in range(n):
        mask[row, order[row, 1 : k + 1]] = True
    mask |= mask.T
    affinity *= mask
    np.fill_diagonal(affinity, 1.0)
    return affinity


def _cluster(candidate: Candidate, linear: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if candidate.family == "tsne":
        embedding = TSNE(
            n_components=2,
            perplexity=candidate.parameter,
            init="pca",
            learning_rate="auto",
            max_iter=1500,
            method="exact",
            metric=candidate.metric,
            random_state=BENCHMARK_SEED,
        ).fit_transform(linear)
        clusters = KMeans(
            n_clusters=9, n_init=100, random_state=BENCHMARK_SEED
        ).fit_predict(embedding)
        return embedding, clusters
    if candidate.family == "spectral_knn":
        neighbors = min(int(candidate.parameter), len(linear) - 1)
        clusters = SpectralClustering(
            n_clusters=9,
            affinity="nearest_neighbors",
            n_neighbors=neighbors,
            assign_labels="cluster_qr",
            random_state=BENCHMARK_SEED,
        ).fit_predict(linear)
        return linear, clusters
    if candidate.family == "spectral_local":
        affinity = _locally_scaled_affinity(linear, int(candidate.parameter))
        clusters = SpectralClustering(
            n_clusters=9,
            affinity="precomputed",
            assign_labels="cluster_qr",
            random_state=BENCHMARK_SEED,
        ).fit_predict(affinity)
        return linear, clusters
    if candidate.family == "isomap":
        neighbors = min(int(candidate.parameter), len(linear) - 1)
        dimensions = min(8, linear.shape[1], len(linear) - 1)
        embedding = Isomap(n_neighbors=neighbors, n_components=dimensions).fit_transform(linear)
        clusters = KMeans(
            n_clusters=9, n_init=100, random_state=BENCHMARK_SEED
        ).fit_predict(embedding)
        return embedding, clusters
    if candidate.family == "ward":
        clusters = AgglomerativeClustering(n_clusters=9, linkage="ward").fit_predict(linear)
        return linear, clusters
    if candidate.family == "average_cosine":
        clusters = AgglomerativeClustering(
            n_clusters=9, linkage="average", metric="cosine"
        ).fit_predict(linear)
        return linear, clusters
    if candidate.family == "gmm":
        covariance_types = ("diag", "tied", "full")
        covariance_type = covariance_types[int(candidate.parameter)]
        clusters = GaussianMixture(
            n_components=9,
            covariance_type=covariance_type,
            n_init=5,
            reg_covar=1e-5,
            max_iter=300,
            random_state=BENCHMARK_SEED,
        ).fit_predict(linear)
        return linear, clusters
    if candidate.family == "kmeans":
        clusters = KMeans(
            n_clusters=9, n_init=100, random_state=BENCHMARK_SEED
        ).fit_predict(linear)
        return linear, clusters
    raise ValueError(f"Unknown family: {candidate.family}")


def build_candidates(profile: str) -> list[Candidate]:
    views = ("frozen", "statistics", "spectral", "temporal", "motion", "all")
    pca_dimensions = (4, 6, 8, 12, 16, 24)
    candidates: list[Candidate] = []
    for view in views:
        for dimensions in pca_dimensions:
            if profile in {"fast", "full"}:
                candidates.extend(
                    Candidate(family, view, dimensions, parameter, metric, normalize)
                    for family, parameters, metrics, normalizations in (
                        ("kmeans", (0,), ("euclidean",), (False, True)),
                        ("ward", (0,), ("euclidean",), (False,)),
                        ("average_cosine", (0,), ("cosine",), (True,)),
                        ("spectral_knn", (4, 6, 8, 10, 12, 16, 20), ("euclidean",), (False, True)),
                        ("spectral_local", (4, 6, 8, 10, 12, 16, 20), ("euclidean",), (False, True)),
                        ("isomap", (4, 6, 8, 10, 12, 16, 20), ("euclidean",), (False, True)),
                    )
                    for parameter in parameters
                    for metric in metrics
                    for normalize in normalizations
                )
            if profile in {"tsne", "full"}:
                candidates.extend(
                    Candidate("tsne", view, dimensions, perplexity, metric, normalize)
                    for perplexity in (4, 5, 6, 8, 10, 12, 15, 18, 20, 25, 30)
                    for metric in ("euclidean", "cosine")
                    for normalize in (False, True)
                )
    unique = {candidate.name: candidate for candidate in candidates}
    return [unique[name] for name in sorted(unique)]


def _safe_silhouette(values: np.ndarray, clusters: np.ndarray) -> float:
    if len(np.unique(clusters)) < 2:
        return float("nan")
    return float(silhouette_score(values, clusters))


def run_search(
    feature_matrix: Path,
    selection_csv: Path,
    output_dir: Path,
    profile: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(feature_matrix, allow_pickle=False) as archive:
        labels_key = "labels" if "labels" in archive.files else "recording_labels"
        recording_labels = archive[labels_key].astype(str)
        features = archive["features"].astype(np.float64)
        feature_names = archive["feature_names"].astype(str)
    manifest = pd.read_csv(selection_csv).set_index("label").loc[recording_labels].reset_index()
    manifest["domain"] = [
        f"{environment}_{float(band):.1f}ghz"
        for environment, band in zip(manifest["environment"], manifest["wifi_band"])
    ]
    domains = sorted(manifest["domain"].unique())
    candidates = build_candidates(profile)
    rows: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    total = len(candidates) * len(domains)
    completed = 0
    linear_cache: dict[tuple[str, str, int], np.ndarray] = {}
    warnings.filterwarnings("ignore", category=UserWarning)
    for candidate in candidates:
        for domain in domains:
            mask = manifest["domain"].to_numpy() == domain
            truth = manifest.loc[mask, "activity"].to_numpy(dtype=str)
            try:
                cache_key = (domain, candidate.view, candidate.pca_components)
                if cache_key not in linear_cache:
                    base_candidate = Candidate(
                        candidate.family,
                        candidate.view,
                        candidate.pca_components,
                        candidate.parameter,
                        candidate.metric,
                        False,
                    )
                    linear_cache[cache_key] = _linear_representation(
                        features[mask], feature_names, base_candidate
                    )
                linear = linear_cache[cache_key]
                if candidate.unit_norm:
                    linear = Normalizer().fit_transform(linear)
                embedding, clusters = _cluster(candidate, linear)
                score = score_clusters(truth, clusters, embedding, permutations=0)
                rows.append(
                    {
                        "candidate": candidate.name,
                        "family": candidate.family,
                        "view": candidate.view,
                        "pca_components": candidate.pca_components,
                        "parameter": candidate.parameter,
                        "metric": candidate.metric,
                        "unit_norm": candidate.unit_norm,
                        "domain": domain,
                        "wifi_band": float(manifest.loc[mask, "wifi_band"].iloc[0]),
                        "recordings": int(mask.sum()),
                        "adjusted_rand_index": score["adjusted_rand_index"],
                        "normalized_mutual_information": score["normalized_mutual_information"],
                        "hungarian_accuracy": score["hungarian_accuracy"],
                        "silhouette": _safe_silhouette(embedding, clusters),
                        "trustworthiness": float(
                            trustworthiness(linear, embedding, n_neighbors=min(5, len(linear) // 2))
                        )
                        if embedding.shape[1] < linear.shape[1]
                        else 1.0,
                    }
                )
            except Exception as exc:  # candidates are deliberately broad
                failures.append(
                    {"candidate": candidate.name, "domain": domain, "error": repr(exc)}
                )
            completed += 1
            if completed % 250 == 0 or completed == total:
                print(f"evaluated {completed}/{total}", flush=True)

    domain_frame = pd.DataFrame(rows).sort_values(["candidate", "domain"])
    summary_rows: list[dict[str, object]] = []
    for candidate, group in domain_frame.groupby("candidate", sort=True):
        if len(group) != len(domains):
            continue
        first = group.iloc[0]
        band24 = group.loc[group["wifi_band"] == 2.4, "adjusted_rand_index"]
        band5 = group.loc[group["wifi_band"] == 5.0, "adjusted_rand_index"]
        summary_rows.append(
            {
                "candidate": candidate,
                "family": first["family"],
                "view": first["view"],
                "pca_components": int(first["pca_components"]),
                "parameter": float(first["parameter"]),
                "metric": first["metric"],
                "unit_norm": bool(first["unit_norm"]),
                "median_ari": float(group["adjusted_rand_index"].median()),
                "mean_ari": float(group["adjusted_rand_index"].mean()),
                "minimum_ari": float(group["adjusted_rand_index"].min()),
                "median_ari_2_4ghz": float(band24.median()),
                "median_ari_5ghz": float(band5.median()),
                "median_nmi": float(group["normalized_mutual_information"].median()),
                "median_accuracy": float(group["hungarian_accuracy"].median()),
                "median_silhouette": float(group["silhouette"].median()),
                "median_trustworthiness": float(group["trustworthiness"].median()),
            }
        )
    summary_frame = pd.DataFrame(summary_rows).sort_values(
        ["median_ari", "minimum_ari", "median_accuracy"], ascending=False
    )
    domain_frame.to_csv(output_dir / "candidate_domain_results.csv", index=False, lineterminator="\n")
    summary_frame.to_csv(output_dir / "candidate_summary.csv", index=False, lineterminator="\n")
    pd.DataFrame(failures).to_csv(output_dir / "candidate_failures.csv", index=False, lineterminator="\n")
    config = {
        "study": "development-only label-free clustering refinement search",
        "profile": profile,
        "seed": BENCHMARK_SEED,
        "candidate_count": len(candidates),
        "domain_count": len(domains),
        "feature_matrix_sha256": _sha256(feature_matrix),
        "selection_csv_sha256": _sha256(selection_csv),
        "labels_used_for_fitting": False,
        "labels_used_for_development_ranking": True,
        "confirmatory_holdout_accessed": False,
    }
    (output_dir / "search_manifest.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(summary_frame.head(20).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Search label-free clustering refinements.")
    parser.add_argument(
        "--feature-matrix",
        type=Path,
        default=Path("results/unsupervised_benchmark_v2/unlabeled_feature_matrix.npz"),
    )
    parser.add_argument(
        "--selection-csv",
        type=Path,
        default=Path("data/wimans_subset/benchmark_selection.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/unsupervised_refinement_search"),
    )
    parser.add_argument("--profile", choices=("fast", "tsne", "full"), default="full")
    args = parser.parse_args()
    run_search(args.feature_matrix, args.selection_csv, args.output_dir, args.profile)


if __name__ == "__main__":
    main()
