from __future__ import annotations

import argparse
import itertools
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, SpectralClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import Normalizer

from scripts.search_unsupervised_refinements import (
    Candidate,
    _cluster,
    _linear_representation,
)
from wimans_pipeline.unsupervised_benchmark import BENCHMARK_SEED, score_clusters


def _candidate_from_row(row: pd.Series) -> Candidate:
    return Candidate(
        family=str(row["family"]),
        view=str(row["view"]),
        pca_components=int(row["pca_components"]),
        parameter=float(row["parameter"]),
        metric=str(row["metric"]),
        unit_norm=bool(row["unit_norm"]),
    )


def select_diverse_pool(frames: list[pd.DataFrame], pool_size: int) -> pd.DataFrame:
    proposals: list[pd.Series] = []
    for frame in frames:
        proposals.extend(
            frame.sort_values([column, "median_ari"], ascending=False).head(count).iloc[index]
            for column, count in (
                ("median_ari", 4),
                ("minimum_ari", 2),
                ("median_ari_2_4ghz", 3),
                ("mean_ari", 2),
            )
            for index in range(count)
        )
    selected: dict[str, pd.Series] = {}
    for row in proposals:
        selected.setdefault(str(row["candidate"]), row)
        if len(selected) >= pool_size:
            break
    if len(selected) < pool_size:
        merged = pd.concat(frames, ignore_index=True).sort_values(
            ["median_ari", "minimum_ari"], ascending=False
        )
        for _, row in merged.iterrows():
            selected.setdefault(str(row["candidate"]), row)
            if len(selected) >= pool_size:
                break
    return pd.DataFrame(selected.values()).reset_index(drop=True)


def _coassociation(partitions: list[np.ndarray]) -> np.ndarray:
    n = len(partitions[0])
    matrix = np.zeros((n, n), dtype=np.float64)
    for labels in partitions:
        matrix += labels[:, None] == labels[None, :]
    matrix /= len(partitions)
    np.fill_diagonal(matrix, 1.0)
    return matrix


def _consensus(partitions: list[np.ndarray], method: str) -> tuple[np.ndarray, np.ndarray]:
    affinity = _coassociation(partitions)
    distance = np.clip(1.0 - affinity, 0.0, 1.0)
    np.fill_diagonal(distance, 0.0)
    if method in {"average", "complete"}:
        clusters = AgglomerativeClustering(
            n_clusters=9, metric="precomputed", linkage=method
        ).fit_predict(distance)
    elif method == "spectral":
        clusters = SpectralClustering(
            n_clusters=9,
            affinity="precomputed",
            assign_labels="cluster_qr",
            random_state=BENCHMARK_SEED,
        ).fit_predict(affinity)
    else:
        raise ValueError(method)
    return distance, clusters


def _member_agreement(partitions: list[np.ndarray]) -> float:
    if len(partitions) < 2:
        return 1.0
    values = [
        adjusted_rand_score(partitions[left], partitions[right])
        for left in range(len(partitions))
        for right in range(left + 1, len(partitions))
    ]
    return float(np.median(values))


def _drop_member_stability(partitions: list[np.ndarray], method: str, official: np.ndarray) -> float:
    if len(partitions) <= 2:
        return float("nan")
    values = []
    for dropped in range(len(partitions)):
        subset = partitions[:dropped] + partitions[dropped + 1 :]
        _, clusters = _consensus(subset, method)
        values.append(adjusted_rand_score(official, clusters))
    return float(np.median(values))


def run_consensus_search(
    feature_matrix: Path,
    selection_csv: Path,
    candidate_summaries: list[Path],
    output_dir: Path,
    pool_size: int,
    max_members: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = [pd.read_csv(path) for path in candidate_summaries]
    pool = select_diverse_pool(frames, pool_size)
    pool.to_csv(output_dir / "consensus_candidate_pool.csv", index=False, lineterminator="\n")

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

    domain_partitions: dict[str, dict[str, np.ndarray]] = {domain: {} for domain in domains}
    linear_cache: dict[tuple[str, str, int], np.ndarray] = {}
    for _, row in pool.iterrows():
        candidate = _candidate_from_row(row)
        for domain in domains:
            mask = manifest["domain"].to_numpy() == domain
            key = (domain, candidate.view, candidate.pca_components)
            if key not in linear_cache:
                base = Candidate(
                    candidate.family,
                    candidate.view,
                    candidate.pca_components,
                    candidate.parameter,
                    candidate.metric,
                    False,
                )
                linear_cache[key] = _linear_representation(features[mask], feature_names, base)
            linear = linear_cache[key]
            if candidate.unit_norm:
                linear = Normalizer().fit_transform(linear)
            _, clusters = _cluster(candidate, linear)
            domain_partitions[domain][candidate.name] = clusters

    names = pool["candidate"].astype(str).tolist()
    rows: list[dict[str, object]] = []
    total = sum(
        len(list(itertools.combinations(names, size)))
        for size in range(2, min(max_members, len(names)) + 1)
    ) * 3
    completed = 0
    for size in range(2, min(max_members, len(names)) + 1):
        for members in itertools.combinations(names, size):
            for method in ("average", "complete", "spectral"):
                for domain in domains:
                    mask = manifest["domain"].to_numpy() == domain
                    truth = manifest.loc[mask, "activity"].to_numpy(dtype=str)
                    partitions = [domain_partitions[domain][name] for name in members]
                    distance, clusters = _consensus(partitions, method)
                    score = score_clusters(truth, clusters, distance, permutations=0)
                    silhouette = (
                        float(silhouette_score(distance, clusters, metric="precomputed"))
                        if len(np.unique(clusters)) > 1
                        else float("nan")
                    )
                    rows.append(
                        {
                            "consensus": f"{method}__{'++'.join(members)}",
                            "method": method,
                            "member_count": size,
                            "members": "|".join(members),
                            "domain": domain,
                            "wifi_band": float(manifest.loc[mask, "wifi_band"].iloc[0]),
                            "adjusted_rand_index": score["adjusted_rand_index"],
                            "normalized_mutual_information": score["normalized_mutual_information"],
                            "hungarian_accuracy": score["hungarian_accuracy"],
                            "consensus_silhouette": silhouette,
                            "member_agreement": _member_agreement(partitions),
                            "drop_member_stability": _drop_member_stability(
                                partitions, method, clusters
                            ),
                        }
                    )
                completed += 1
                if completed % 500 == 0 or completed == total:
                    print(f"evaluated {completed}/{total} consensus configurations", flush=True)

    domain_frame = pd.DataFrame(rows).sort_values(["consensus", "domain"])
    summary_rows: list[dict[str, object]] = []
    for consensus, group in domain_frame.groupby("consensus", sort=True):
        first = group.iloc[0]
        band24 = group.loc[group["wifi_band"] == 2.4, "adjusted_rand_index"]
        band5 = group.loc[group["wifi_band"] == 5.0, "adjusted_rand_index"]
        summary_rows.append(
            {
                "consensus": consensus,
                "method": first["method"],
                "member_count": int(first["member_count"]),
                "members": first["members"],
                "median_ari": float(group["adjusted_rand_index"].median()),
                "mean_ari": float(group["adjusted_rand_index"].mean()),
                "minimum_ari": float(group["adjusted_rand_index"].min()),
                "median_ari_2_4ghz": float(band24.median()),
                "median_ari_5ghz": float(band5.median()),
                "median_nmi": float(group["normalized_mutual_information"].median()),
                "median_accuracy": float(group["hungarian_accuracy"].median()),
                "median_consensus_silhouette": float(group["consensus_silhouette"].median()),
                "median_member_agreement": float(group["member_agreement"].median()),
                "median_drop_member_stability": float(group["drop_member_stability"].median()),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values(
        ["median_ari", "minimum_ari", "median_drop_member_stability"], ascending=False
    )
    domain_frame.to_csv(output_dir / "consensus_domain_results.csv", index=False, lineterminator="\n")
    summary.to_csv(output_dir / "consensus_summary.csv", index=False, lineterminator="\n")
    manifest_payload = {
        "study": "development-only consensus refinement search",
        "seed": BENCHMARK_SEED,
        "pool_size": len(pool),
        "max_members": max_members,
        "configuration_count": len(summary),
        "labels_used_for_fitting": False,
        "labels_used_for_development_ranking": True,
        "confirmatory_holdout_accessed": False,
    }
    (output_dir / "consensus_manifest.json").write_text(
        json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(summary.head(20).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Search co-association consensus refinements.")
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
        "--candidate-summaries",
        type=Path,
        nargs="+",
        default=[
            Path("results/unsupervised_refinement_search_fast/candidate_summary.csv"),
            Path("results/unsupervised_refinement_search_tsne/candidate_summary.csv"),
        ],
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/unsupervised_consensus_search"),
    )
    parser.add_argument("--pool-size", type=int, default=12)
    parser.add_argument("--max-members", type=int, default=5)
    args = parser.parse_args()
    run_consensus_search(
        args.feature_matrix,
        args.selection_csv,
        args.candidate_summaries,
        args.output_dir,
        args.pool_size,
        args.max_members,
    )


if __name__ == "__main__":
    main()
