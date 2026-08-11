from __future__ import annotations

import json
import math
import hashlib
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score

from .unsupervised_benchmark import (
    BENCHMARK_SEED,
    BenchmarkMethod,
    cluster_unlabeled,
    extract_motion_signature,
    fit_representation,
    score_clusters,
)


FROZEN_HOLDOUT_METHOD = BenchmarkMethod(
    name="motion_signature_pca8_tsne15_kmeans",
    prefixes=("stat_", "spectrum_", "spectral_", "temporal_", "correlation_"),
    pca_components=8,
)
BASELINE_METHOD = BenchmarkMethod(
    name="amplitude_statistics_pca8_kmeans",
    prefixes=("stat_", "correlation_"),
    pca_components=8,
)


def fixed_tsne_embedding(features: np.ndarray, seed: int = BENCHMARK_SEED) -> np.ndarray:
    """Apply the frozen nonlinear embedding without labels or tunable callbacks."""
    values = np.asarray(features, dtype=float)
    if values.ndim != 2 or len(values) <= 15:
        raise ValueError("The frozen t-SNE configuration requires more than 15 samples")
    return TSNE(
        n_components=2,
        perplexity=15.0,
        init="pca",
        learning_rate="auto",
        max_iter=1500,
        method="exact",
        random_state=seed,
    ).fit_transform(values)


def fixed_unlabeled_activity_clusters(
    features: np.ndarray, feature_names: Sequence[str], seed: int = BENCHMARK_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Return embedding and clusters; the API intentionally accepts no labels."""
    linear, _ = fit_representation(features, feature_names, FROZEN_HOLDOUT_METHOD)
    embedding = fixed_tsne_embedding(linear, seed)
    clusters = cluster_unlabeled(embedding, clusters=9, seed=seed)
    return embedding, clusters


def _random_initialization_stability(
    linear_features: np.ndarray, runs: int = 10,
) -> float:
    assignments: list[np.ndarray] = []
    for run in range(runs):
        embedding = TSNE(
            n_components=2,
            perplexity=15.0,
            init="random",
            learning_rate="auto",
            max_iter=1500,
            method="exact",
            random_state=BENCHMARK_SEED + run,
        ).fit_transform(linear_features)
        assignments.append(
            KMeans(n_clusters=9, n_init=100, random_state=BENCHMARK_SEED).fit_predict(embedding)
        )
    similarities = [
        adjusted_rand_score(assignments[left], assignments[right])
        for left in range(runs) for right in range(left + 1, runs)
    ]
    return float(np.median(similarities))


def _combined_permutation_p_value(
    labels: Sequence[np.ndarray], assignments: Sequence[np.ndarray],
    permutations: int, seed: int,
) -> float:
    observed = float(np.mean([
        adjusted_rand_score(truth, clusters)
        for truth, clusters in zip(labels, assignments)
    ]))
    rng = np.random.default_rng(seed)
    null = np.empty(permutations, dtype=float)
    for index in range(permutations):
        null[index] = np.mean([
            adjusted_rand_score(rng.permutation(truth), clusters)
            for truth, clusters in zip(labels, assignments)
        ])
    return float((1 + np.sum(null >= observed)) / (permutations + 1))


def _permute_within_blocks(
    rng: np.random.Generator, labels: np.ndarray, blocks: np.ndarray,
) -> np.ndarray:
    permuted = labels.copy()
    for block in np.unique(blocks):
        indices = np.flatnonzero(blocks == block)
        permuted[indices] = rng.permutation(permuted[indices])
    return permuted


def _blocked_permutation_p_value(
    labels: np.ndarray, clusters: np.ndarray, blocks: np.ndarray,
    permutations: int, seed: int,
) -> float:
    observed = float(adjusted_rand_score(labels, clusters))
    rng = np.random.default_rng(seed)
    null = np.asarray([
        adjusted_rand_score(_permute_within_blocks(rng, labels, blocks), clusters)
        for _ in range(permutations)
    ])
    return float((1 + np.sum(null >= observed)) / (permutations + 1))


def _combined_blocked_permutation_p_value(
    labels: Sequence[np.ndarray], assignments: Sequence[np.ndarray],
    blocks: Sequence[np.ndarray], permutations: int, seed: int,
) -> float:
    observed = float(np.mean([
        adjusted_rand_score(truth, clusters)
        for truth, clusters in zip(labels, assignments)
    ]))
    rng = np.random.default_rng(seed)
    null = np.empty(permutations, dtype=float)
    for index in range(permutations):
        null[index] = np.mean([
            adjusted_rand_score(_permute_within_blocks(rng, truth, block), clusters)
            for truth, clusters, block in zip(labels, assignments, blocks)
        ])
    return float((1 + np.sum(null >= observed)) / (permutations + 1))


def _render_report(
    rows: Sequence[dict[str, Any]], count_rows: Sequence[dict[str, Any]],
    band_rows: Sequence[dict[str, Any]], activity_rows: Sequence[dict[str, Any]],
    summary: dict[str, Any],
) -> str:
    lines = [
        "# Confirmatory Label-Free WiMANS Generalization Holdout", "",
        f"**Confirmatory result: {'SUCCESS' if summary['success'] else 'DID NOT MEET THE FROZEN GATE'}**", "",
        "The method was frozen after experiments on three-user recordings. This report evaluates "
        "972 previously untouched recordings containing two, four, or five simultaneous users. "
        "All users in an evaluated recording perform the same activity. Labels are read only after "
        "the embedding and cluster assignments have been produced.", "",
        "## Frozen method", "",
        "1. CSI amplitude only; no video and no activity annotations.",
        "2. Robust temporal, spectral, and cross-link motion signature.",
        "3. Robust scaling and eight-dimensional PCA fitted independently within each room/band/user-count stratum.",
        "4. Deterministic exact t-SNE with perplexity 15 and PCA initialization.",
        "5. K-Means with k=9, matching the declared WiMANS activity ontology.", "",
        "## Results by number of simultaneous users", "",
        "| Users | Recordings | Median ARI | Median NMI | Median recovery | Median baseline ARI |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in count_rows:
        lines.append(
            f"| {row['number_of_users']} | {row['recordings']} | {row['median_ari']:.3f} | "
            f"{row['median_nmi']:.3f} | {row['median_accuracy']:.3f} | {row['median_baseline_ari']:.3f} |"
        )
    lines.extend(["", "## Results by Wi-Fi band", "",
                  "| Band | Recordings | Median ARI | Median recovery |",
                  "|---:|---:|---:|---:|"])
    for row in band_rows:
        lines.append(
            f"| {row['wifi_band']:.1f} GHz | {row['recordings']} | "
            f"{row['median_ari']:.3f} | {row['median_accuracy']:.3f} |"
        )
    lines.extend(["", "## Results by independent stratum", "",
                  "| Users | Domain | n | ARI | NMI | Recovery | block p | Random-init stability |",
                  "|---:|---|---:|---:|---:|---:|---:|---:|"])
    for row in rows:
        lines.append(
            f"| {row['number_of_users']} | {row['domain']} | {row['recordings']} | "
            f"{row['adjusted_rand_index']:.3f} | {row['normalized_mutual_information']:.3f} | "
            f"{row['hungarian_accuracy']:.3f} | {row['blocked_permutation_p_value']:.4f} | "
            f"{row['random_initialization_stability']:.3f} |"
        )
    lines.extend(["", "## Post-hoc recovery by activity", "",
                  "| Activity | Correct | Total | Recovery |",
                  "|---|---:|---:|---:|"])
    for row in sorted(activity_rows, key=lambda item: (-item["recovery_accuracy"], item["activity"])):
        lines.append(
            f"| {row['activity']} | {row['correct']} | {row['total']} | "
            f"{row['recovery_accuracy']:.3f} |"
        )
    lines.extend([
        "", "## Statistical summary", "",
        f"- median ARI across 18 strata: `{summary['median_ari']:.3f}`",
        f"- 95% bootstrap interval for median ARI: "
        f"`[{summary['ari_bootstrap_ci_95'][0]:.3f}, {summary['ari_bootstrap_ci_95'][1]:.3f}]`",
        f"- median post-hoc recovery accuracy: `{summary['median_hungarian_accuracy']:.3f}`",
        f"- combined stratified permutation p-value: `{summary['combined_permutation_p_value']:.4f}`",
        f"- collection-block-preserving permutation p-value: "
        f"`{summary['combined_blocked_permutation_p_value']:.4f}`",
        f"- paired Wilcoxon p-value versus the frozen PCA/K-Means baseline: "
        f"`{summary['paired_wilcoxon_p_value_vs_baseline']:.3g}`", "",
        "## Interpretation boundary", "",
        "This experiment tests label-free discovery of a shared activity performed by several users. "
        "It does not prove that different simultaneous activities can be assigned to individual people. "
        "The latter remains a separate source-separation problem; the video-guided study demonstrates "
        "recoverability under supervision but is not part of this unlabeled claim.", "",
    ])
    return "\n".join(lines)


def _render_pdf(path: Path, report: str) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    lines = report.splitlines()
    with PdfPages(path, metadata={"Title": "WiMANS Unsupervised Generalization Holdout",
                                  "CreationDate": None, "ModDate": None}) as pdf:
        for start in range(0, len(lines), 48):
            figure = plt.figure(figsize=(8.27, 11.69))
            figure.text(0.06, 0.97, "\n".join(lines[start:start + 48]), va="top",
                        family="monospace", fontsize=7)
            pdf.savefig(figure)
            plt.close(figure)


def _plot_results(path: Path, frame: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    user_counts = sorted(int(value) for value in frame["number_of_users"].unique())
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    positions = np.arange(len(frame))
    axes[0].plot(positions, frame["baseline_ari"], "o", label="PCA + K-Means baseline")
    axes[0].plot(positions, frame["adjusted_rand_index"], "o", label="frozen nonlinear method")
    for index, row in frame.reset_index(drop=True).iterrows():
        axes[0].plot(
            [index, index], [row["baseline_ari"], row["adjusted_rand_index"]],
            color="0.75", linewidth=0.8, zorder=0,
        )
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title("Paired stratum ARI")
    axes[0].set_xlabel("room/band/user-count stratum")
    axes[0].set_ylabel("adjusted Rand index")
    axes[0].legend(fontsize=8)

    enhanced = [
        frame.loc[frame["number_of_users"] == users, "adjusted_rand_index"].to_numpy()
        for users in user_counts
    ]
    baseline = [
        frame.loc[frame["number_of_users"] == users, "baseline_ari"].to_numpy()
        for users in user_counts
    ]
    offsets = np.arange(len(user_counts))
    axes[1].boxplot(baseline, positions=offsets - 0.17, widths=0.28, patch_artist=True,
                    boxprops={"facecolor": "#b8c4ce"}, medianprops={"color": "black"})
    axes[1].boxplot(enhanced, positions=offsets + 0.17, widths=0.28, patch_artist=True,
                    boxprops={"facecolor": "#2f80ed"}, medianprops={"color": "black"})
    axes[1].set_xticks(offsets, [str(value) for value in user_counts])
    axes[1].set_title("ARI by simultaneous users")
    axes[1].set_xlabel("number of users")
    axes[1].set_ylabel("adjusted Rand index")

    accuracy = [
        frame.loc[frame["number_of_users"] == users, "hungarian_accuracy"].to_numpy()
        for users in user_counts
    ]
    axes[2].boxplot(accuracy, tick_labels=[str(value) for value in user_counts], patch_artist=True,
                    boxprops={"facecolor": "#27ae60"}, medianprops={"color": "black"})
    axes[2].axhline(1 / 9, color="#c0392b", linestyle="--", label="nine-class chance")
    axes[2].set_title("Post-hoc activity recovery")
    axes[2].set_xlabel("number of users")
    axes[2].set_ylabel("Hungarian-matched accuracy")
    axes[2].legend(fontsize=8)
    for axis in axes:
        axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(array: np.ndarray) -> str:
    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(str(values.shape).encode("ascii"))
    digest.update(values.tobytes())
    return digest.hexdigest()


def run_generalization_holdout(
    subset_dir: Path, output_dir: Path, permutations: int = 1999,
    stability_runs: int = 10,
) -> dict[str, Path]:
    subset_dir = subset_dir.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(subset_dir / "benchmark_selection.csv")
    expected_counts = {2, 4, 5}
    actual_counts = set(int(value) for value in manifest["number_of_users"].unique())
    if actual_counts != expected_counts:
        raise ValueError(f"Expected untouched user counts {expected_counts}; found {actual_counts}")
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

    vectors: list[np.ndarray] = []
    feature_names: tuple[str, ...] | None = None
    provenance: list[dict[str, Any]] = []
    for row in manifest.itertuples(index=False):
        path = subset_dir / row.relative_path
        array = np.load(path, allow_pickle=False)
        vector, names = extract_motion_signature(array)
        if feature_names is None:
            feature_names = names
        elif feature_names != names:
            raise ValueError("Feature names changed between holdout recordings")
        vectors.append(vector)
        provenance.append({
            "label": row.label, "bytes": path.stat().st_size,
            "shape": list(array.shape), "sha256": row.sha256,
        })
    assert feature_names is not None
    features = np.vstack(vectors)
    np.savez_compressed(
        output_dir / "holdout_feature_matrix.npz",
        recording_labels=manifest["label"].to_numpy(dtype=str),
        features=features, feature_names=np.asarray(feature_names, dtype=str),
    )

    rows: list[dict[str, Any]] = []
    assignment_rows: list[dict[str, Any]] = []
    truths: list[np.ndarray] = []
    official_assignments: list[np.ndarray] = []
    collection_blocks: list[np.ndarray] = []
    for stratum_index, stratum in enumerate(sorted(manifest["stratum"].unique())):
        mask = manifest["stratum"].to_numpy() == stratum
        current = features[mask]
        linear, _ = fit_representation(current, feature_names, FROZEN_HOLDOUT_METHOD)
        embedding = fixed_tsne_embedding(linear)
        clusters = cluster_unlabeled(embedding)
        score = score_clusters(
            manifest.loc[mask, "activity"], clusters, embedding,
            permutations=permutations, seed=BENCHMARK_SEED + stratum_index,
        )
        baseline_linear, _ = fit_representation(current, feature_names, BASELINE_METHOD)
        baseline_clusters = cluster_unlabeled(baseline_linear)
        baseline_ari = float(adjusted_rand_score(manifest.loc[mask, "activity"], baseline_clusters))
        users = int(manifest.loc[mask, "number_of_users"].iloc[0])
        domain = str(manifest.loc[mask, "domain"].iloc[0])
        wifi_band = float(manifest.loc[mask, "wifi_band"].iloc[0])
        stability = _random_initialization_stability(linear, stability_runs)
        row = {
            "stratum": stratum, "number_of_users": users, "domain": domain,
            "wifi_band": wifi_band,
            "recordings": int(np.sum(mask)), "baseline_ari": baseline_ari,
            "random_initialization_stability": stability,
            **{key: value for key, value in score.items() if key != "cluster_mapping"},
        }
        truth = manifest.loc[mask, "activity"].to_numpy(dtype=object)
        blocks = manifest.loc[mask, "collection_block"].to_numpy(dtype=object)
        row["blocked_permutation_p_value"] = _blocked_permutation_p_value(
            truth, clusters, blocks, permutations, BENCHMARK_SEED + 1000 + stratum_index
        )
        rows.append(row)
        truths.append(truth)
        official_assignments.append(clusters)
        collection_blocks.append(blocks)
        mapping = score["cluster_mapping"]
        for label, activity, cluster, point in zip(
            manifest.loc[mask, "label"], truth, clusters, embedding
        ):
            assignment_rows.append({
                "label": label, "number_of_users": users, "domain": domain,
                "activity_evaluation_only": activity, "cluster": int(cluster),
                "mapped_activity_evaluation_only": mapping.get(int(cluster), ""),
                "embedding_x": float(point[0]), "embedding_y": float(point[1]),
            })

    result_frame = pd.DataFrame(rows)
    count_rows: list[dict[str, Any]] = []
    for users, group in result_frame.groupby("number_of_users", sort=True):
        count_rows.append({
            "number_of_users": int(users),
            "recordings": int(group["recordings"].sum()),
            "median_ari": float(group["adjusted_rand_index"].median()),
            "minimum_ari": float(group["adjusted_rand_index"].min()),
            "median_nmi": float(group["normalized_mutual_information"].median()),
            "median_accuracy": float(group["hungarian_accuracy"].median()),
            "median_baseline_ari": float(group["baseline_ari"].median()),
        })
    band_rows: list[dict[str, Any]] = []
    for wifi_band, group in result_frame.groupby("wifi_band", sort=True):
        band_rows.append({
            "wifi_band": float(wifi_band),
            "recordings": int(group["recordings"].sum()),
            "median_ari": float(group["adjusted_rand_index"].median()),
            "median_accuracy": float(group["hungarian_accuracy"].median()),
        })

    aris = result_frame["adjusted_rand_index"].to_numpy(dtype=float)
    accuracies = result_frame["hungarian_accuracy"].to_numpy(dtype=float)
    baseline = result_frame["baseline_ari"].to_numpy(dtype=float)
    stability = result_frame["random_initialization_stability"].to_numpy(dtype=float)
    rng = np.random.default_rng(BENCHMARK_SEED)
    bootstrap = np.asarray([
        np.median(rng.choice(aris, len(aris), replace=True)) for _ in range(1999)
    ])
    combined_p = _combined_permutation_p_value(
        truths, official_assignments, permutations, BENCHMARK_SEED
    )
    combined_blocked_p = _combined_blocked_permutation_p_value(
        truths, official_assignments, collection_blocks, permutations, BENCHMARK_SEED
    )
    try:
        wilcoxon_p = float(wilcoxon(aris, baseline, alternative="greater").pvalue)
    except ValueError:
        wilcoxon_p = 1.0
    per_count_positive = all(row["median_ari"] > 0 for row in count_rows)
    criteria = {
        "median_ari_at_least_0_30": bool(np.median(aris) >= 0.30),
        "median_accuracy_at_least_0_50": bool(np.median(accuracies) >= 0.50),
        "combined_permutation_p_at_most_0_001": bool(combined_p <= 0.001),
        "positive_median_ari_for_every_user_count": bool(per_count_positive),
        "median_random_initialization_stability_at_least_0_50": bool(np.median(stability) >= 0.50),
        "median_ari_improvement_over_baseline_at_least_0_05": bool(np.median(aris - baseline) >= 0.05),
    }
    summary = {
        "recordings": int(len(manifest)), "groups": int(manifest["group"].nunique()),
        "strata": int(len(rows)), "activities": int(manifest["activity"].nunique()),
        "user_counts": sorted(actual_counts), "frozen_method": asdict(FROZEN_HOLDOUT_METHOD),
        "median_ari": float(np.median(aris)), "minimum_ari": float(np.min(aris)),
        "ari_bootstrap_ci_95": [float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))],
        "median_hungarian_accuracy": float(np.median(accuracies)),
        "median_baseline_ari": float(np.median(baseline)),
        "median_ari_improvement_over_baseline": float(np.median(aris - baseline)),
        "median_random_initialization_stability": float(np.median(stability)),
        "combined_permutation_p_value": combined_p,
        "combined_blocked_permutation_p_value": combined_blocked_p,
        "paired_wilcoxon_p_value_vs_baseline": wilcoxon_p,
        "criteria": criteria, "success": all(criteria.values()),
        "labels_used_during_fitting": False,
    }

    result_frame.to_csv(output_dir / "holdout_stratum_results.csv", index=False, lineterminator="\n")
    pd.DataFrame(count_rows).to_csv(output_dir / "holdout_user_count_summary.csv", index=False, lineterminator="\n")
    pd.DataFrame(band_rows).to_csv(output_dir / "holdout_band_summary.csv", index=False, lineterminator="\n")
    pd.DataFrame(assignment_rows).to_csv(output_dir / "holdout_cluster_assignments.csv", index=False, lineterminator="\n")
    assignment_frame = pd.DataFrame(assignment_rows)
    activity_rows: list[dict[str, Any]] = []
    for activity, group in assignment_frame.groupby("activity_evaluation_only", sort=True):
        correct = int(np.sum(group["mapped_activity_evaluation_only"] == activity))
        activity_rows.append({
            "activity": activity, "correct": correct, "total": int(len(group)),
            "recovery_accuracy": float(correct / len(group)),
        })
    pd.DataFrame(activity_rows).to_csv(
        output_dir / "holdout_activity_recovery.csv", index=False, lineterminator="\n"
    )
    pd.DataFrame(provenance).to_csv(output_dir / "holdout_input_provenance.csv", index=False, lineterminator="\n")
    summary_path = output_dir / "holdout_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = _render_report(rows, count_rows, band_rows, activity_rows, summary)
    report_path = output_dir / "unsupervised_holdout_report.md"
    report_path.write_text(report, encoding="utf-8", newline="\n")
    pdf_path = output_dir / "unsupervised_holdout_report.pdf"
    _render_pdf(pdf_path, report)
    plot_path = output_dir / "holdout_results.png"
    _plot_results(plot_path, result_frame)
    manifest_path = output_dir / "holdout_manifest.json"
    manifest_path.write_text(json.dumps({
        "study": "confirmatory label-free WiMANS homogeneous-activity generalization",
        "selection_manifest_sha256": _file_sha256(subset_dir / "benchmark_selection.csv"),
        "frozen_method": asdict(FROZEN_HOLDOUT_METHOD),
        "baseline_method": asdict(BASELINE_METHOD),
        "seed": BENCHMARK_SEED,
        "permutations": permutations,
        "stability_runs": stability_runs,
        "feature_matrix_array_sha256": _array_sha256(features),
        "labels_used_during_fitting": False,
        "success": summary["success"],
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"summary": summary_path, "report": report_path, "pdf_report": pdf_path,
            "stratum_results": output_dir / "holdout_stratum_results.csv",
            "plot": plot_path, "manifest": manifest_path}
