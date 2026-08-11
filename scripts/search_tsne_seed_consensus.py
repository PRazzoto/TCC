from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score

from wimans_pipeline.unsupervised_benchmark import (
    BENCHMARK_SEED,
    BenchmarkMethod,
    fit_representation,
    score_clusters,
)


METHOD = BenchmarkMethod(
    "motion_signature_pca8", ("stat_", "spectrum_", "spectral_", "temporal_", "correlation_"), 8
)


def _tsne_partition(linear: np.ndarray, seed: int, init: str) -> np.ndarray:
    embedding = TSNE(
        n_components=2,
        perplexity=15.0,
        init=init,
        learning_rate="auto",
        max_iter=1500,
        method="exact",
        random_state=seed,
    ).fit_transform(linear)
    return KMeans(n_clusters=9, n_init=100, random_state=BENCHMARK_SEED).fit_predict(embedding)


def _align_to_reference(reference: np.ndarray, partition: np.ndarray) -> np.ndarray:
    reference_labels = sorted(np.unique(reference).tolist())
    partition_labels = sorted(np.unique(partition).tolist())
    counts = np.zeros((len(partition_labels), len(reference_labels)), dtype=int)
    for row, label in enumerate(partition_labels):
        for column, target in enumerate(reference_labels):
            counts[row, column] = int(np.sum((partition == label) & (reference == target)))
    rows, columns = linear_sum_assignment(-counts)
    mapping = {partition_labels[row]: reference_labels[column] for row, column in zip(rows, columns)}
    return np.asarray([mapping[int(label)] for label in partition], dtype=int)


def _majority_consensus(
    reference: np.ndarray, partitions: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    aligned = np.stack([reference] + [_align_to_reference(reference, item) for item in partitions])
    output = np.empty(len(reference), dtype=int)
    confidence = np.empty(len(reference), dtype=float)
    for index in range(len(reference)):
        counts = np.bincount(aligned[:, index], minlength=9)
        maximum = int(np.max(counts))
        winners = np.flatnonzero(counts == maximum)
        output[index] = int(reference[index]) if reference[index] in winners else int(winners[0])
        confidence[index] = maximum / len(aligned)
    return output, confidence


def _coassociation_consensus(
    partitions: list[np.ndarray], method: str
) -> np.ndarray:
    n = len(partitions[0])
    affinity = np.zeros((n, n), dtype=float)
    for partition in partitions:
        affinity += partition[:, None] == partition[None, :]
    affinity /= len(partitions)
    np.fill_diagonal(affinity, 1.0)
    if method == "average":
        distance = np.clip(1.0 - affinity, 0.0, 1.0)
        np.fill_diagonal(distance, 0.0)
        return AgglomerativeClustering(
            n_clusters=9, metric="precomputed", linkage="average"
        ).fit_predict(distance)
    return SpectralClustering(
        n_clusters=9,
        affinity="precomputed",
        assign_labels="cluster_qr",
        random_state=BENCHMARK_SEED,
    ).fit_predict(affinity)


def run_search(
    feature_matrix: Path,
    selection_csv: Path,
    output_dir: Path,
    max_seeds: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(feature_matrix, allow_pickle=False) as archive:
        labels = archive["labels"].astype(str)
        features = archive["features"].astype(np.float64)
        feature_names = archive["feature_names"].astype(str)
    manifest = pd.read_csv(selection_csv).set_index("label").loc[labels].reset_index()
    manifest["domain"] = [
        f"{environment}_{float(band):.1f}ghz"
        for environment, band in zip(manifest["environment"], manifest["wifi_band"])
    ]
    seed_counts = sorted(set([3, 5, 10, 15, 20, max_seeds]))
    rows = []
    confidence_rows = []
    for domain_index, domain in enumerate(sorted(manifest["domain"].unique())):
        mask = manifest["domain"].to_numpy() == domain
        truth = manifest.loc[mask, "activity"].to_numpy(dtype=str)
        linear, _ = fit_representation(features[mask], feature_names, METHOD)
        official = _tsne_partition(linear, BENCHMARK_SEED, "pca")
        random_partitions = [
            _tsne_partition(linear, BENCHMARK_SEED + run, "random")
            for run in range(max_seeds)
        ]
        for count in seed_counts:
            selected = random_partitions[:count]
            majority, confidence = _majority_consensus(official, selected)
            candidates = {
                "majority": majority,
                "coassociation_average": _coassociation_consensus([official] + selected, "average"),
                "coassociation_spectral": _coassociation_consensus([official] + selected, "spectral"),
            }
            for method, clusters in candidates.items():
                score = score_clusters(truth, clusters, linear, permutations=0)
                rows.append({
                    "method": method,
                    "seed_count": count,
                    "domain": domain,
                    "wifi_band": float(manifest.loc[mask, "wifi_band"].iloc[0]),
                    "adjusted_rand_index": score["adjusted_rand_index"],
                    "normalized_mutual_information": score["normalized_mutual_information"],
                    "hungarian_accuracy": score["hungarian_accuracy"],
                    "agreement_with_official": adjusted_rand_score(official, clusters),
                    "mean_vote_confidence": float(np.mean(confidence)),
                })
            for label, value in zip(manifest.loc[mask, "label"], confidence):
                confidence_rows.append({
                    "label": label,
                    "domain": domain,
                    "seed_count": count,
                    "confidence": float(value),
                })
        print(f"completed {domain_index + 1}/6 domains", flush=True)

    domain_frame = pd.DataFrame(rows)
    summary_rows = []
    for (method, count), group in domain_frame.groupby(["method", "seed_count"], sort=True):
        band24 = group.loc[group["wifi_band"] == 2.4, "adjusted_rand_index"]
        band5 = group.loc[group["wifi_band"] == 5.0, "adjusted_rand_index"]
        summary_rows.append({
            "method": method,
            "seed_count": int(count),
            "median_ari": float(group["adjusted_rand_index"].median()),
            "mean_ari": float(group["adjusted_rand_index"].mean()),
            "minimum_ari": float(group["adjusted_rand_index"].min()),
            "median_ari_2_4ghz": float(band24.median()),
            "median_ari_5ghz": float(band5.median()),
            "median_nmi": float(group["normalized_mutual_information"].median()),
            "median_accuracy": float(group["hungarian_accuracy"].median()),
            "median_agreement_with_official": float(group["agreement_with_official"].median()),
            "median_vote_confidence": float(group["mean_vote_confidence"].median()),
        })
    summary = pd.DataFrame(summary_rows).sort_values(
        ["median_ari", "minimum_ari"], ascending=False
    )
    domain_frame.to_csv(output_dir / "seed_consensus_domain_results.csv", index=False, lineterminator="\n")
    summary.to_csv(output_dir / "seed_consensus_summary.csv", index=False, lineterminator="\n")
    pd.DataFrame(confidence_rows).to_csv(
        output_dir / "seed_vote_confidence.csv", index=False, lineterminator="\n"
    )
    (output_dir / "seed_consensus_manifest.json").write_text(
        json.dumps({
            "study": "development-only t-SNE seed consensus search",
            "max_random_seeds": max_seeds,
            "seed": BENCHMARK_SEED,
            "labels_used_during_fitting": False,
            "labels_used_for_development_ranking": True,
            "confirmatory_holdout_accessed": False,
        }, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(summary.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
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
        default=Path("results/unsupervised_seed_consensus_search"),
    )
    parser.add_argument("--max-seeds", type=int, default=30)
    args = parser.parse_args()
    run_search(args.feature_matrix, args.selection_csv, args.output_dir, args.max_seeds)


if __name__ == "__main__":
    main()
