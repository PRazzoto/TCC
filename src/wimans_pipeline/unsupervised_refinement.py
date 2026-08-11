from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import wilcoxon
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap, TSNE
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import Normalizer, RobustScaler

from .unsupervised_benchmark import BENCHMARK_SEED, score_clusters


FEATURE_VIEWS: dict[str, tuple[str, ...]] = {
    "frozen": ("stat_", "spectrum_", "spectral_", "temporal_", "correlation_"),
    "motion": ("spectrum_", "spectral_", "temporal_", "correlation_"),
    "temporal": ("stat_", "temporal_", "correlation_"),
    "statistics": ("stat_", "correlation_"),
}


@dataclass(frozen=True)
class ConsensusMember:
    name: str
    family: str
    view: str
    pca_components: int
    neighbors: int
    unit_norm: bool = False


FROZEN_CONSENSUS_MEMBERS = (
    ConsensusMember("motion_knn", "spectral_knn", "motion", 6, 4),
    ConsensusMember("motion_local", "spectral_local", "motion", 4, 8),
    ConsensusMember("temporal_isomap", "isomap", "temporal", 8, 4, True),
    ConsensusMember("full_knn", "spectral_knn", "frozen", 8, 8),
)

PERFORMANCE_CONSENSUS_MEMBERS = (
    ConsensusMember("frozen_local", "spectral_local", "frozen", 4, 6),
    ConsensusMember("motion_local", "spectral_local", "motion", 4, 8),
    ConsensusMember("statistics_local", "spectral_local", "statistics", 12, 4),
    ConsensusMember("temporal_isomap", "isomap", "temporal", 8, 4, True),
    ConsensusMember("frozen_tsne", "tsne", "frozen", 8, 15),
)


def _select_columns(feature_names: Sequence[str], view: str) -> np.ndarray:
    prefixes = FEATURE_VIEWS[view]
    columns = np.asarray(
        [index for index, name in enumerate(feature_names) if str(name).startswith(prefixes)],
        dtype=int,
    )
    if len(columns) == 0:
        raise ValueError(f"Feature view {view!r} selected no columns")
    return columns


def _linear_view(
    features: np.ndarray, feature_names: Sequence[str], member: ConsensusMember
) -> np.ndarray:
    values = np.asarray(features, dtype=np.float64)
    columns = _select_columns(feature_names, member.view)
    transformed = RobustScaler(quantile_range=(10.0, 90.0)).fit_transform(values[:, columns])
    dimensions = min(member.pca_components, len(values) - 1, len(columns))
    transformed = PCA(
        n_components=dimensions,
        svd_solver="full",
        random_state=BENCHMARK_SEED,
    ).fit_transform(transformed)
    if member.unit_norm:
        transformed = Normalizer().fit_transform(transformed)
    return transformed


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


def _member_partition(
    values: np.ndarray, member: ConsensusMember, seed: int
) -> np.ndarray:
    neighbors = min(member.neighbors, len(values) - 1)
    if member.family == "spectral_knn":
        return SpectralClustering(
            n_clusters=9,
            affinity="nearest_neighbors",
            n_neighbors=neighbors,
            assign_labels="cluster_qr",
            random_state=seed,
        ).fit_predict(values)
    if member.family == "spectral_local":
        affinity = _locally_scaled_affinity(values, neighbors)
        return SpectralClustering(
            n_clusters=9,
            affinity="precomputed",
            assign_labels="cluster_qr",
            random_state=seed,
        ).fit_predict(affinity)
    if member.family == "isomap":
        dimensions = min(8, values.shape[1], len(values) - 1)
        embedding = Isomap(
            n_neighbors=neighbors, n_components=dimensions
        ).fit_transform(values)
        return KMeans(n_clusters=9, n_init=100, random_state=seed).fit_predict(embedding)
    if member.family == "tsne":
        embedding = TSNE(
            n_components=2,
            perplexity=float(member.neighbors),
            init="pca",
            learning_rate="auto",
            max_iter=1500,
            method="exact",
            random_state=seed,
        ).fit_transform(values)
        return KMeans(n_clusters=9, n_init=100, random_state=seed).fit_predict(embedding)
    raise ValueError(f"Unsupported consensus family: {member.family}")


def coassociation_matrix(partitions: Sequence[np.ndarray]) -> np.ndarray:
    if len(partitions) < 2:
        raise ValueError("Consensus requires at least two partitions")
    arrays = [np.asarray(partition, dtype=int) for partition in partitions]
    if len({len(partition) for partition in arrays}) != 1:
        raise ValueError("All partitions must have the same length")
    matrix = np.zeros((len(arrays[0]), len(arrays[0])), dtype=np.float64)
    for partition in arrays:
        matrix += partition[:, None] == partition[None, :]
    matrix /= len(arrays)
    np.fill_diagonal(matrix, 1.0)
    return matrix


def consensus_from_partitions(partitions: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    affinity = coassociation_matrix(partitions)
    distance = np.clip(1.0 - affinity, 0.0, 1.0)
    np.fill_diagonal(distance, 0.0)
    clusters = AgglomerativeClustering(
        n_clusters=9,
        metric="precomputed",
        linkage="average",
    ).fit_predict(distance)
    return distance, clusters


def _linear_views(
    features: np.ndarray,
    feature_names: Sequence[str],
    members: Sequence[ConsensusMember],
) -> dict[str, np.ndarray]:
    return {
        member.name: _linear_view(features, feature_names, member)
        for member in members
    }


def _partitions_from_linear_views(
    views: dict[str, np.ndarray], seed: int, members: Sequence[ConsensusMember]
) -> dict[str, np.ndarray]:
    return {
        member.name: _member_partition(views[member.name], member, seed)
        for member in members
    }


def fixed_consensus_activity_clusters(
    features: np.ndarray,
    feature_names: Sequence[str],
    seed: int = BENCHMARK_SEED,
    members: Sequence[ConsensusMember] = FROZEN_CONSENSUS_MEMBERS,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Create the frozen consensus without accepting activity or identity labels."""
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or len(values) < 9:
        raise ValueError("features must be a 2D matrix with at least nine recordings")
    views = _linear_views(values, feature_names, members)
    partitions = _partitions_from_linear_views(views, seed, members)
    distance, clusters = consensus_from_partitions(list(partitions.values()))
    return distance, clusters, partitions


def _drop_member_stability(partitions: dict[str, np.ndarray], official: np.ndarray) -> float:
    arrays = list(partitions.values())
    similarities = []
    for dropped in range(len(arrays)):
        _, clusters = consensus_from_partitions(arrays[:dropped] + arrays[dropped + 1 :])
        similarities.append(adjusted_rand_score(official, clusters))
    return float(np.median(similarities))


def _seed_stability(
    views: dict[str, np.ndarray], runs: int, members: Sequence[ConsensusMember]
) -> float:
    assignments = [
        consensus_from_partitions(
            list(
                _partitions_from_linear_views(
                    views, BENCHMARK_SEED + run, members
                ).values()
            )
        )[1]
        for run in range(runs)
    ]
    similarities = [
        adjusted_rand_score(assignments[left], assignments[right])
        for left in range(runs)
        for right in range(left + 1, runs)
    ]
    return float(np.median(similarities)) if similarities else 1.0


def _permute_within_blocks(
    rng: np.random.Generator, labels: np.ndarray, blocks: np.ndarray
) -> np.ndarray:
    permuted = labels.copy()
    for block in np.unique(blocks):
        indices = np.flatnonzero(blocks == block)
        permuted[indices] = rng.permutation(permuted[indices])
    return permuted


def _combined_permutation_p_value(
    truths: Sequence[np.ndarray],
    assignments: Sequence[np.ndarray],
    blocks: Sequence[np.ndarray] | None,
    permutations: int,
    seed: int,
) -> float:
    observed = float(np.mean([
        adjusted_rand_score(truth, clusters)
        for truth, clusters in zip(truths, assignments)
    ]))
    rng = np.random.default_rng(seed)
    null = np.empty(permutations, dtype=np.float64)
    for index in range(permutations):
        permuted = [
            rng.permutation(truth)
            if blocks is None
            else _permute_within_blocks(rng, truth, current_blocks)
            for position, truth in enumerate(truths)
            for current_blocks in ([None] if blocks is None else [blocks[position]])
        ]
        null[index] = np.mean([
            adjusted_rand_score(truth, clusters)
            for truth, clusters in zip(permuted, assignments)
        ])
    return float((1 + np.sum(null >= observed)) / (permutations + 1))


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _render_report(
    summary: dict[str, Any],
    count_rows: Sequence[dict[str, Any]],
    band_rows: Sequence[dict[str, Any]],
    activity_rows: Sequence[dict[str, Any]],
    members: Sequence[ConsensusMember],
) -> str:
    lines = [
        "# Post-hoc Unsupervised Consensus Refinement", "",
        "**Status: exploratory refinement; not a new confirmatory test**", "",
        "The four-member method was selected only on the three-user development population. "
        "It was then frozen and applied to the already-inspected 2/4/5-user feature matrix. "
        "Activity labels are used only after clustering.", "",
        "## Frozen consensus", "",
    ]
    for member in members:
        lines.append(
            f"- `{member.name}`: {member.family}, {member.view} view, "
            f"PCA-{member.pca_components}, neighbors={member.neighbors}, "
            f"unit_norm={member.unit_norm}"
        )
    lines.extend([
        "- equal-weight co-association matrix",
        "- average-linkage agglomeration into the known nine activity groups", "",
        "## Aggregate comparison", "",
        "| Measure | Frozen confirmatory method | Consensus refinement | Change |",
        "|---|---:|---:|---:|",
        f"| Median ARI | {summary['original_median_ari']:.3f} | "
        f"{summary['median_ari']:.3f} | {summary['median_ari_change']:+.3f} |",
        f"| Median recovery | {summary['original_median_accuracy']:.3f} | "
        f"{summary['median_accuracy']:.3f} | {summary['median_accuracy_change']:+.3f} |",
        f"| Median 2.4 GHz ARI | {summary['original_median_ari_2_4ghz']:.3f} | "
        f"{summary['median_ari_2_4ghz']:.3f} | {summary['median_ari_2_4ghz_change']:+.3f} |",
        f"| Median 5 GHz ARI | {summary['original_median_ari_5ghz']:.3f} | "
        f"{summary['median_ari_5ghz']:.3f} | {summary['median_ari_5ghz_change']:+.3f} |", "",
        f"- combined permutation p-value: `{summary['combined_permutation_p_value']:.4f}`",
        f"- collection-block-preserving p-value: "
        f"`{summary['combined_blocked_permutation_p_value']:.4f}`",
        f"- paired one-sided Wilcoxon p-value versus the original method: "
        f"`{summary['paired_wilcoxon_p_value_vs_original']:.4g}`",
        f"- median member-drop stability: `{summary['median_drop_member_stability']:.3f}`",
        f"- median seed stability: `{summary['median_seed_stability']:.3f}`", "",
        "## Results by simultaneous users", "",
        "| Users | Recordings | Median ARI | Median recovery |",
        "|---:|---:|---:|---:|",
    ])
    for row in count_rows:
        lines.append(
            f"| {row['number_of_users']} | {row['recordings']} | "
            f"{row['median_ari']:.3f} | {row['median_accuracy']:.3f} |"
        )
    lines.extend([
        "", "## Results by Wi-Fi band", "",
        "| Band | Recordings | Median ARI | Median recovery |",
        "|---:|---:|---:|---:|",
    ])
    for row in band_rows:
        lines.append(
            f"| {row['wifi_band']:.1f} GHz | {row['recordings']} | "
            f"{row['median_ari']:.3f} | {row['median_accuracy']:.3f} |"
        )
    lines.extend([
        "", "## Post-hoc activity recovery", "",
        "| Activity | Correct | Total | Recovery |",
        "|---|---:|---:|---:|",
    ])
    for row in activity_rows:
        lines.append(
            f"| {row['activity']} | {row['correct']} | {row['total']} | "
            f"{row['recovery_accuracy']:.3f} |"
        )
    lines.extend([
        "", "## Interpretation boundary", "",
        "This comparison is useful engineering evidence but cannot replace the original frozen "
        "holdout result because weaknesses of that holdout were known before consensus development. "
        "The scene still contains a shared activity, not different person-specific activities.", "",
    ])
    return "\n".join(lines)


def run_consensus_refinement(
    feature_matrix: Path,
    selection_csv: Path,
    original_results_csv: Path,
    output_dir: Path,
    permutations: int = 1999,
    stability_runs: int = 10,
    members: Sequence[ConsensusMember] = FROZEN_CONSENSUS_MEMBERS,
    configuration_name: str = "balanced",
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(feature_matrix, allow_pickle=False) as archive:
        labels_key = "recording_labels" if "recording_labels" in archive.files else "labels"
        recording_labels = archive[labels_key].astype(str)
        features = archive["features"].astype(np.float64)
        feature_names = archive["feature_names"].astype(str)
    manifest = pd.read_csv(selection_csv).set_index("label").loc[recording_labels].reset_index()
    manifest["domain"] = [
        f"{environment}_{float(band):.1f}ghz"
        for environment, band in zip(manifest["environment"], manifest["wifi_band"])
    ]
    manifest["stratum"] = [
        f"users{users}_{domain}"
        for users, domain in zip(manifest["number_of_users"], manifest["domain"])
    ]
    manifest["collection_block"] = [
        f"group{group}_block{(int(sample_index) - 1) // 9}"
        for group, sample_index in zip(manifest["group"], manifest["sample_index"])
    ]
    original = pd.read_csv(original_results_csv).set_index("stratum")

    rows: list[dict[str, Any]] = []
    assignment_rows: list[dict[str, Any]] = []
    truths: list[np.ndarray] = []
    assignments: list[np.ndarray] = []
    blocks: list[np.ndarray] = []
    for stratum_index, stratum in enumerate(sorted(manifest["stratum"].unique())):
        mask = manifest["stratum"].to_numpy() == stratum
        current = features[mask]
        views = _linear_views(current, feature_names, members)
        partitions = _partitions_from_linear_views(views, BENCHMARK_SEED, members)
        distance, clusters = consensus_from_partitions(list(partitions.values()))
        truth = manifest.loc[mask, "activity"].to_numpy(dtype=str)
        score = score_clusters(
            truth,
            clusters,
            distance,
            permutations=permutations,
            seed=BENCHMARK_SEED + stratum_index,
        )
        users = int(manifest.loc[mask, "number_of_users"].iloc[0])
        domain = str(manifest.loc[mask, "domain"].iloc[0])
        wifi_band = float(manifest.loc[mask, "wifi_band"].iloc[0])
        rows.append({
            "stratum": stratum,
            "number_of_users": users,
            "domain": domain,
            "wifi_band": wifi_band,
            "recordings": int(mask.sum()),
            "original_adjusted_rand_index": float(original.loc[stratum, "adjusted_rand_index"]),
            "original_hungarian_accuracy": float(original.loc[stratum, "hungarian_accuracy"]),
            "drop_member_stability": _drop_member_stability(partitions, clusters),
            "seed_stability": _seed_stability(views, stability_runs, members),
            **{key: value for key, value in score.items() if key != "cluster_mapping"},
        })
        mapping = score["cluster_mapping"]
        for label, activity, cluster in zip(manifest.loc[mask, "label"], truth, clusters):
            assignment_rows.append({
                "label": label,
                "stratum": stratum,
                "number_of_users": users,
                "domain": domain,
                "activity_evaluation_only": activity,
                "cluster": int(cluster),
                "mapped_activity_evaluation_only": mapping.get(int(cluster), ""),
            })
        truths.append(truth)
        assignments.append(clusters)
        blocks.append(manifest.loc[mask, "collection_block"].to_numpy(dtype=str))

    frame = pd.DataFrame(rows).sort_values("stratum")
    assignment_frame = pd.DataFrame(assignment_rows)
    count_rows = [
        {
            "number_of_users": int(users),
            "recordings": int(group["recordings"].sum()),
            "median_ari": float(group["adjusted_rand_index"].median()),
            "median_accuracy": float(group["hungarian_accuracy"].median()),
        }
        for users, group in frame.groupby("number_of_users", sort=True)
    ]
    band_rows = [
        {
            "wifi_band": float(band),
            "recordings": int(group["recordings"].sum()),
            "median_ari": float(group["adjusted_rand_index"].median()),
            "median_accuracy": float(group["hungarian_accuracy"].median()),
        }
        for band, group in frame.groupby("wifi_band", sort=True)
    ]
    activity_rows = []
    for activity, group in assignment_frame.groupby("activity_evaluation_only", sort=True):
        correct = int(np.sum(group["mapped_activity_evaluation_only"] == activity))
        activity_rows.append({
            "activity": activity,
            "correct": correct,
            "total": int(len(group)),
            "recovery_accuracy": float(correct / len(group)),
        })

    aris = frame["adjusted_rand_index"].to_numpy(dtype=float)
    old_aris = frame["original_adjusted_rand_index"].to_numpy(dtype=float)
    accuracies = frame["hungarian_accuracy"].to_numpy(dtype=float)
    old_accuracies = frame["original_hungarian_accuracy"].to_numpy(dtype=float)
    band24 = frame["wifi_band"].to_numpy(dtype=float) == 2.4
    band5 = frame["wifi_band"].to_numpy(dtype=float) == 5.0
    try:
        paired_p = float(wilcoxon(aris, old_aris, alternative="greater").pvalue)
    except ValueError:
        paired_p = 1.0
    summary = {
        "study": "post-hoc unsupervised consensus refinement",
        "configuration": configuration_name,
        "confirmatory_status": "not_applicable_already_inspected_holdout",
        "recordings": int(len(manifest)),
        "strata": int(len(frame)),
        "labels_used_during_fitting": False,
        "members": [asdict(member) for member in members],
        "median_ari": float(np.median(aris)),
        "original_median_ari": float(np.median(old_aris)),
        "median_ari_change": float(np.median(aris) - np.median(old_aris)),
        "median_accuracy": float(np.median(accuracies)),
        "original_median_accuracy": float(np.median(old_accuracies)),
        "median_accuracy_change": float(np.median(accuracies) - np.median(old_accuracies)),
        "median_ari_2_4ghz": float(np.median(aris[band24])),
        "original_median_ari_2_4ghz": float(np.median(old_aris[band24])),
        "median_ari_2_4ghz_change": float(np.median(aris[band24]) - np.median(old_aris[band24])),
        "median_ari_5ghz": float(np.median(aris[band5])),
        "original_median_ari_5ghz": float(np.median(old_aris[band5])),
        "median_ari_5ghz_change": float(np.median(aris[band5]) - np.median(old_aris[band5])),
        "minimum_ari": float(np.min(aris)),
        "median_drop_member_stability": float(frame["drop_member_stability"].median()),
        "median_seed_stability": float(frame["seed_stability"].median()),
        "combined_permutation_p_value": _combined_permutation_p_value(
            truths, assignments, None, permutations, BENCHMARK_SEED
        ),
        "combined_blocked_permutation_p_value": _combined_permutation_p_value(
            truths, assignments, blocks, permutations, BENCHMARK_SEED
        ),
        "paired_wilcoxon_p_value_vs_original": paired_p,
        "refinement_improved_median_ari": bool(np.median(aris) > np.median(old_aris)),
    }

    frame.to_csv(output_dir / "refinement_stratum_results.csv", index=False, lineterminator="\n")
    assignment_frame.to_csv(
        output_dir / "refinement_cluster_assignments.csv", index=False, lineterminator="\n"
    )
    pd.DataFrame(count_rows).to_csv(
        output_dir / "refinement_user_count_summary.csv", index=False, lineterminator="\n"
    )
    pd.DataFrame(band_rows).to_csv(
        output_dir / "refinement_band_summary.csv", index=False, lineterminator="\n"
    )
    pd.DataFrame(activity_rows).to_csv(
        output_dir / "refinement_activity_recovery.csv", index=False, lineterminator="\n"
    )
    summary_path = output_dir / "refinement_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path = output_dir / "consensus_refinement_report.md"
    report_path.write_text(
        _render_report(summary, count_rows, band_rows, activity_rows, members),
        encoding="utf-8",
        newline="\n",
    )
    manifest_path = output_dir / "refinement_manifest.json"
    manifest_path.write_text(
        json.dumps({
            "seed": BENCHMARK_SEED,
            "permutations": permutations,
            "stability_runs": stability_runs,
            "feature_matrix_sha256": _file_sha256(feature_matrix),
            "selection_csv_sha256": _file_sha256(selection_csv),
            "original_results_sha256": _file_sha256(original_results_csv),
            "configuration": configuration_name,
            "members": [asdict(member) for member in members],
            "labels_used_during_fitting": False,
            "confirmatory_status": "not_applicable_already_inspected_holdout",
        }, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "summary": summary_path,
        "report": report_path,
        "stratum_results": output_dir / "refinement_stratum_results.csv",
        "manifest": manifest_path,
    }
