from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata, spearmanr
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from .unsupervised_benchmark import BENCHMARK_SEED, cluster_unlabeled, fit_representation, score_clusters
from .unsupervised_holdout import FROZEN_HOLDOUT_METHOD, fixed_tsne_embedding


def align_partition(reference: np.ndarray, partition: np.ndarray) -> np.ndarray:
    """Align arbitrary cluster identifiers using overlap only, never activity labels."""
    reference = np.asarray(reference, dtype=int)
    partition = np.asarray(partition, dtype=int)
    if reference.shape != partition.shape:
        raise ValueError("reference and partition must have identical shapes")
    reference_labels = sorted(np.unique(reference).tolist())
    partition_labels = sorted(np.unique(partition).tolist())
    counts = np.zeros((len(partition_labels), len(reference_labels)), dtype=int)
    for row, label in enumerate(partition_labels):
        for column, target in enumerate(reference_labels):
            counts[row, column] = int(np.sum((partition == label) & (reference == target)))
    rows, columns = linear_sum_assignment(-counts)
    mapping = {partition_labels[row]: reference_labels[column] for row, column in zip(rows, columns)}
    return np.asarray([mapping[int(label)] for label in partition], dtype=int)


def _random_tsne_partitions(linear: np.ndarray, runs: int) -> list[np.ndarray]:
    partitions = []
    for run in range(runs):
        embedding = TSNE(
            n_components=2,
            perplexity=15.0,
            init="random",
            learning_rate="auto",
            max_iter=1500,
            method="exact",
            random_state=BENCHMARK_SEED + run,
        ).fit_transform(linear)
        partitions.append(
            KMeans(n_clusters=9, n_init=100, random_state=BENCHMARK_SEED).fit_predict(embedding)
        )
    return partitions


def _centroid_margin(embedding: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    labels = sorted(np.unique(clusters).tolist())
    centroids = np.stack([np.mean(embedding[clusters == label], axis=0) for label in labels])
    distances = np.sqrt(np.sum((embedding[:, None, :] - centroids[None, :, :]) ** 2, axis=2))
    ordered = np.sort(distances, axis=1)
    return np.clip((ordered[:, 1] - ordered[:, 0]) / np.maximum(ordered[:, 1], 1e-12), 0.0, 1.0)


def fixed_activity_clusters_with_confidence(
    features: np.ndarray,
    feature_names: Sequence[str],
    stability_runs: int = 10,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Run the frozen method and label-free per-recording confidence diagnostics."""
    if stability_runs < 1:
        raise ValueError("stability_runs must be positive")
    linear, _ = fit_representation(features, feature_names, FROZEN_HOLDOUT_METHOD)
    embedding = fixed_tsne_embedding(linear)
    official = cluster_unlabeled(embedding)
    aligned = np.stack([
        align_partition(official, partition)
        for partition in _random_tsne_partitions(linear, stability_runs)
    ])
    seed_confidence = np.mean(aligned == official[None, :], axis=0)
    margin = _centroid_margin(embedding, official)
    seed_rank = rankdata(seed_confidence, method="average") / len(seed_confidence)
    margin_rank = rankdata(margin, method="average") / len(margin)
    combined = 0.5 * (seed_rank + margin_rank)
    diagnostics = {
        "seed_assignment_confidence": seed_confidence.astype(np.float64),
        "embedding_centroid_margin": margin.astype(np.float64),
        "combined_confidence": combined.astype(np.float64),
        "aligned_seed_partitions": aligned.astype(np.int16),
    }
    return embedding, official, diagnostics


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _render_report(summary: dict[str, Any], curve: pd.DataFrame) -> str:
    lines = [
        "# Label-Free Confidence Audit for the Frozen WiMANS Pipeline", "",
        "The official cluster assignments are unchanged. Confidence uses only agreement across "
        "random t-SNE initializations and distance to the assigned embedding centroid. Activity "
        "labels are consulted only after confidence values are frozen.", "",
        "## Aggregate result", "",
        f"- recordings: `{summary['recordings']}`",
        f"- official post-hoc recovery: `{summary['overall_accuracy']:.3f}`",
        f"- median seed assignment confidence: `{summary['median_seed_confidence']:.3f}`",
        f"- median embedding margin: `{summary['median_centroid_margin']:.3f}`", "",
        "## Selective recovery", "",
        "| Confidence | Coverage | Selected | Accuracy | 95% bootstrap CI | Change vs all |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in curve.itertuples(index=False):
        lines.append(
            f"| {row.confidence_metric} | {row.coverage:.0%} | {row.selected} | "
            f"{row.accuracy:.3f} | [{row.bootstrap_ci_low:.3f}, {row.bootstrap_ci_high:.3f}] | "
            f"{row.accuracy_change:+.3f} |"
        )
    lines.extend([
        "", "## Association with correctness (evaluation only)", "",
        "| Confidence | Spearman | ROC AUC | Stratified permutation p |",
        "|---|---:|---:|---:|",
    ])
    for metric, values in summary["confidence_correctness_association"].items():
        lines.append(
            f"| {metric} | {values['spearman_with_correctness']:.3f} | "
            f"{values['roc_auc_for_correctness']:.3f} | "
            f"{values['stratified_permutation_p_value']:.4f} |"
        )
    lines.extend([
        "", "Activity labels were used only for this post-hoc correctness audit; neither the "
        "cluster assignments nor confidence values receive a label argument.",
        "", "## Interpretation", "",
        "Selective accuracy is diagnostic, not a replacement for full-coverage performance. "
        "A useful confidence signal should improve recovery as coverage decreases. If it does not, "
        "the pipeline must expose the score as instability information rather than calibrated "
        "probability.", "",
    ])
    return "\n".join(lines)


def _plot_confidence(path: Path, curve: pd.DataFrame, recordings: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    labels = {
        "seed_assignment_confidence": "seed agreement",
        "embedding_centroid_margin": "centroid margin",
        "combined_confidence": "combined confidence",
    }
    colors = {
        "seed_assignment_confidence": "#2f80ed",
        "embedding_centroid_margin": "#f2994a",
        "combined_confidence": "#219653",
    }
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for metric, group in curve.groupby("confidence_metric", sort=False):
        ordered = group.sort_values("coverage")
        x = ordered["coverage"].to_numpy(dtype=float) * 100
        y = ordered["accuracy"].to_numpy(dtype=float) * 100
        low = ordered["bootstrap_ci_low"].to_numpy(dtype=float) * 100
        high = ordered["bootstrap_ci_high"].to_numpy(dtype=float) * 100
        axes[0].plot(x, y, marker="o", label=labels[metric], color=colors[metric])
        axes[0].fill_between(x, low, high, color=colors[metric], alpha=0.12)
    axes[0].axhline(
        recordings["correct_evaluation_only"].mean() * 100,
        color="0.25",
        linestyle="--",
        label="full-coverage result",
    )
    axes[0].set_xlabel("retained coverage (%)")
    axes[0].set_ylabel("post-hoc recovery (%)")
    axes[0].set_title("Selective recovery without label-based confidence")
    axes[0].set_xticks([25, 50, 75, 100])
    axes[0].grid(alpha=0.2)
    axes[0].legend(fontsize=8)

    incorrect = recordings.loc[
        ~recordings["correct_evaluation_only"], "combined_confidence"
    ].to_numpy(dtype=float)
    correct = recordings.loc[
        recordings["correct_evaluation_only"], "combined_confidence"
    ].to_numpy(dtype=float)
    axes[1].boxplot(
        [incorrect, correct],
        tick_labels=["incorrect", "correct"],
        patch_artist=True,
        boxprops={"facecolor": "#9ecae1"},
        medianprops={"color": "black"},
    )
    axes[1].set_ylabel("combined confidence")
    axes[1].set_title("Confidence distribution after evaluation")
    axes[1].grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run_confidence_audit(
    feature_matrix: Path,
    selection_csv: Path,
    output_dir: Path,
    stability_runs: int = 10,
    permutations: int = 1999,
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

    rows = []
    stratum_rows = []
    for stratum in sorted(manifest["stratum"].unique()):
        mask = manifest["stratum"].to_numpy() == stratum
        embedding, clusters, diagnostics = fixed_activity_clusters_with_confidence(
            features[mask], feature_names, stability_runs
        )
        truth = manifest.loc[mask, "activity"].to_numpy(dtype=str)
        score = score_clusters(truth, clusters, embedding, permutations=0)
        mapping = score["cluster_mapping"]
        predictions = np.asarray([mapping[int(cluster)] for cluster in clusters], dtype=str)
        correct = predictions == truth
        stratum_rows.append({
            "stratum": stratum,
            "number_of_users": int(manifest.loc[mask, "number_of_users"].iloc[0]),
            "wifi_band": float(manifest.loc[mask, "wifi_band"].iloc[0]),
            "recordings": int(mask.sum()),
            "adjusted_rand_index": score["adjusted_rand_index"],
            "hungarian_accuracy": score["hungarian_accuracy"],
            "seed_partition_stability": float(np.median([
                adjusted_rand_score(diagnostics["aligned_seed_partitions"][left],
                                    diagnostics["aligned_seed_partitions"][right])
                for left in range(stability_runs)
                for right in range(left + 1, stability_runs)
            ])) if stability_runs > 1 else 1.0,
        })
        for local_index, label in enumerate(manifest.loc[mask, "label"]):
            rows.append({
                "label": label,
                "stratum": stratum,
                "number_of_users": int(manifest.loc[mask, "number_of_users"].iloc[0]),
                "wifi_band": float(manifest.loc[mask, "wifi_band"].iloc[0]),
                "activity_evaluation_only": truth[local_index],
                "mapped_activity_evaluation_only": predictions[local_index],
                "correct_evaluation_only": bool(correct[local_index]),
                "cluster": int(clusters[local_index]),
                "embedding_x": float(embedding[local_index, 0]),
                "embedding_y": float(embedding[local_index, 1]),
                "seed_assignment_confidence": float(
                    diagnostics["seed_assignment_confidence"][local_index]
                ),
                "embedding_centroid_margin": float(
                    diagnostics["embedding_centroid_margin"][local_index]
                ),
                "combined_confidence": float(diagnostics["combined_confidence"][local_index]),
            })

    frame = pd.DataFrame(rows)
    overall_accuracy = float(frame["correct_evaluation_only"].mean())
    curve_rows = []
    metrics = (
        "seed_assignment_confidence",
        "embedding_centroid_margin",
        "combined_confidence",
    )
    coverages = (1.0, 0.75, 0.50, 0.25)
    for metric_index, metric in enumerate(metrics):
        for coverage_index, coverage in enumerate(coverages):
            selected_indices = []
            for _, group in frame.groupby("stratum", sort=True):
                count = max(1, int(np.ceil(len(group) * coverage)))
                selected_indices.extend(
                    group.sort_values([metric, "label"], ascending=[False, True]).head(count).index
                )
            selected = frame.loc[selected_indices]
            accuracy = float(selected["correct_evaluation_only"].mean())
            rng = np.random.default_rng(
                BENCHMARK_SEED + 100 * metric_index + coverage_index
            )
            bootstrap = np.empty(permutations, dtype=float)
            selected_groups = [
                group["correct_evaluation_only"].astype(float).to_numpy()
                for _, group in selected.groupby("stratum", sort=True)
            ]
            for run in range(permutations):
                values = np.concatenate([
                    rng.choice(group, size=len(group), replace=True)
                    for group in selected_groups
                ])
                bootstrap[run] = float(np.mean(values))
            curve_rows.append({
                "confidence_metric": metric,
                "coverage": coverage,
                "selected": int(len(selected)),
                "accuracy": accuracy,
                "accuracy_change": accuracy - overall_accuracy,
                "bootstrap_ci_low": float(np.quantile(bootstrap, 0.025)),
                "bootstrap_ci_high": float(np.quantile(bootstrap, 0.975)),
            })
    curve = pd.DataFrame(curve_rows)
    correlations = {}
    correct_numeric = frame["correct_evaluation_only"].astype(int).to_numpy()
    rng = np.random.default_rng(BENCHMARK_SEED)
    stratum_indices = [group.index.to_numpy() for _, group in frame.groupby("stratum", sort=True)]
    for metric in metrics:
        values = frame[metric].to_numpy(dtype=float)
        observed = float(spearmanr(values, correct_numeric).statistic)
        null = np.empty(permutations, dtype=float)
        for run in range(permutations):
            permuted = correct_numeric.copy()
            for indices in stratum_indices:
                permuted[indices] = rng.permutation(permuted[indices])
            null[run] = float(spearmanr(values, permuted).statistic)
        correlations[metric] = {
            "spearman_with_correctness": observed,
            "roc_auc_for_correctness": float(roc_auc_score(correct_numeric, values)),
            "stratified_permutation_p_value": float(
                (1 + np.sum(null >= observed)) / (permutations + 1)
            ),
        }
    summary = {
        "study": "post-hoc confidence audit of frozen confirmatory assignments",
        "recordings": int(len(frame)),
        "stability_runs": stability_runs,
        "permutations": permutations,
        "labels_used_for_clustering_or_confidence": False,
        "labels_used_for_posthoc_calibration_audit": True,
        "overall_accuracy": overall_accuracy,
        "median_seed_confidence": float(frame["seed_assignment_confidence"].median()),
        "median_centroid_margin": float(frame["embedding_centroid_margin"].median()),
        "confidence_correctness_association": correlations,
    }
    frame.to_csv(output_dir / "recording_confidence.csv", index=False, lineterminator="\n")
    pd.DataFrame(stratum_rows).to_csv(
        output_dir / "confidence_stratum_results.csv", index=False, lineterminator="\n"
    )
    curve.to_csv(output_dir / "selective_recovery_curve.csv", index=False, lineterminator="\n")
    summary_path = output_dir / "confidence_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path = output_dir / "confidence_audit_report.md"
    report_path.write_text(_render_report(summary, curve), encoding="utf-8", newline="\n")
    plot_path = output_dir / "confidence_selective_recovery.png"
    _plot_confidence(plot_path, curve, frame)
    manifest_path = output_dir / "confidence_manifest.json"
    manifest_path.write_text(json.dumps({
        "seed": BENCHMARK_SEED,
        "stability_runs": stability_runs,
        "permutations": permutations,
        "feature_matrix_sha256": _file_sha256(feature_matrix),
        "selection_csv_sha256": _file_sha256(selection_csv),
        "labels_used_for_clustering_or_confidence": False,
        "confidence_function_parameters": list(
            inspect.signature(fixed_activity_clusters_with_confidence).parameters
        ),
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "summary": summary_path,
        "report": report_path,
        "plot": plot_path,
        "manifest": manifest_path,
    }
