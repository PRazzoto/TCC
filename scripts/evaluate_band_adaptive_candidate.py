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
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import RobustScaler

from wimans_pipeline.unsupervised_benchmark import BENCHMARK_SEED, score_clusters


TEMPORAL_PREFIXES = ("stat_", "temporal_", "correlation_")


def fixed_2_4ghz_clusters(
    features: np.ndarray, feature_names: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Frozen development-selected 2.4 GHz candidate; accepts no labels."""
    columns = np.asarray(
        [index for index, name in enumerate(feature_names) if str(name).startswith(TEMPORAL_PREFIXES)],
        dtype=int,
    )
    values = RobustScaler(quantile_range=(10.0, 90.0)).fit_transform(features[:, columns])
    values = PCA(
        n_components=min(24, len(values) - 1, values.shape[1]),
        svd_solver="full",
        random_state=BENCHMARK_SEED,
    ).fit_transform(values)
    embedding = TSNE(
        n_components=2,
        perplexity=18.0,
        init="pca",
        learning_rate="auto",
        max_iter=1500,
        method="exact",
        metric="cosine",
        random_state=BENCHMARK_SEED,
    ).fit_transform(values)
    clusters = KMeans(n_clusters=9, n_init=100, random_state=BENCHMARK_SEED).fit_predict(
        embedding
    )
    return embedding, clusters


def run(feature_matrix: Path, selection_csv: Path, original_csv: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(feature_matrix, allow_pickle=False) as archive:
        labels = archive["recording_labels"].astype(str)
        features = archive["features"].astype(np.float64)
        feature_names = archive["feature_names"].astype(str)
    manifest = pd.read_csv(selection_csv).set_index("label").loc[labels].reset_index()
    manifest["domain"] = [
        f"{environment}_{float(band):.1f}ghz"
        for environment, band in zip(manifest["environment"], manifest["wifi_band"])
    ]
    manifest["stratum"] = [
        f"users{users}_{domain}"
        for users, domain in zip(manifest["number_of_users"], manifest["domain"])
    ]
    original = pd.read_csv(original_csv).set_index("stratum")
    rows = []
    for stratum in sorted(manifest["stratum"].unique()):
        mask = manifest["stratum"].to_numpy() == stratum
        band = float(manifest.loc[mask, "wifi_band"].iloc[0])
        old = original.loc[stratum]
        if band == 2.4:
            embedding, clusters = fixed_2_4ghz_clusters(features[mask], feature_names)
            score = score_clusters(
                manifest.loc[mask, "activity"].to_numpy(dtype=str),
                clusters,
                embedding,
                permutations=0,
            )
            ari = float(score["adjusted_rand_index"])
            accuracy = float(score["hungarian_accuracy"])
            source = "temporal_pca24_tsne18_cosine"
        else:
            ari = float(old["adjusted_rand_index"])
            accuracy = float(old["hungarian_accuracy"])
            source = "original_frozen_pca8_tsne15"
        rows.append({
            "stratum": stratum,
            "number_of_users": int(manifest.loc[mask, "number_of_users"].iloc[0]),
            "wifi_band": band,
            "source": source,
            "adjusted_rand_index": ari,
            "hungarian_accuracy": accuracy,
            "original_adjusted_rand_index": float(old["adjusted_rand_index"]),
            "original_hungarian_accuracy": float(old["hungarian_accuracy"]),
        })
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "band_adaptive_stratum_results.csv", index=False, lineterminator="\n")
    summary = {
        "study": "post-hoc band-adaptive candidate",
        "confirmatory_status": "not_applicable_already_inspected_holdout",
        "labels_used_during_fitting": False,
        "median_ari": float(frame["adjusted_rand_index"].median()),
        "original_median_ari": float(frame["original_adjusted_rand_index"].median()),
        "median_accuracy": float(frame["hungarian_accuracy"].median()),
        "original_median_accuracy": float(frame["original_hungarian_accuracy"].median()),
        "median_ari_2_4ghz": float(
            frame.loc[frame["wifi_band"] == 2.4, "adjusted_rand_index"].median()
        ),
        "original_median_ari_2_4ghz": float(
            frame.loc[frame["wifi_band"] == 2.4, "original_adjusted_rand_index"].median()
        ),
        "minimum_ari": float(frame["adjusted_rand_index"].min()),
    }
    (output_dir / "band_adaptive_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--feature-matrix",
        type=Path,
        default=Path("results/unsupervised_generalization_holdout/holdout_feature_matrix.npz"),
    )
    parser.add_argument(
        "--selection-csv",
        type=Path,
        default=Path("data/wimans_generalization_holdout/benchmark_selection.csv"),
    )
    parser.add_argument(
        "--original-results",
        type=Path,
        default=Path("results/unsupervised_generalization_holdout/holdout_stratum_results.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/unsupervised_band_adaptive_candidate"),
    )
    args = parser.parse_args()
    run(args.feature_matrix, args.selection_csv, args.original_results, args.output_dir)


if __name__ == "__main__":
    main()
