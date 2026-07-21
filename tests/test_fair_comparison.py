from __future__ import annotations

import numpy as np

from wimans_pipeline.fair_comparison import (
    ExperimentConfig,
    RunResult,
    aggregate_results,
    align_components,
    component_alignment_score,
    default_configs,
    histogram_mutual_information,
    independence_metrics,
    pairwise_ari,
    relative_reconstruction_error,
    render_fair_report,
)


def test_align_components_reorders_and_corrects_sign() -> None:
    t = np.linspace(0, 2 * np.pi, 200)
    reference = np.column_stack([np.sin(t), np.cos(t), np.sin(2 * t)])
    candidate = np.column_stack([-reference[:, 2], reference[:, 0], -reference[:, 1]])

    aligned, order, signs = align_components(reference, candidate)

    assert list(order) == [1, 2, 0]
    assert np.allclose(aligned, reference)
    assert np.all(np.isin(signs, [-1, 1]))
    assert component_alignment_score(reference, candidate) > 0.999


def test_pairwise_ari_reports_identical_clusterings_as_one() -> None:
    labels = np.array([0, 0, 1, 1, 2, 2])

    assert pairwise_ari([labels, labels.copy(), labels.copy()]) == 1.0


def test_independence_metrics_detect_correlated_components() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=300)
    correlated = np.column_stack([x, x + 0.01 * rng.normal(size=300), rng.normal(size=300)])
    independent = rng.normal(size=(300, 3))

    corr_metrics = independence_metrics(correlated)
    indep_metrics = independence_metrics(independent)

    assert corr_metrics["instant_abs_corr_mean"] > indep_metrics["instant_abs_corr_mean"]
    assert corr_metrics["mutual_information_mean"] > 0
    assert histogram_mutual_information(x, x) > histogram_mutual_information(x, rng.normal(size=300))


def test_relative_reconstruction_error_zero_for_identical_arrays() -> None:
    x = np.arange(12, dtype=float).reshape(4, 3)

    assert relative_reconstruction_error(x, x.copy()) == 0.0


def test_aggregate_results_marks_grouped_reconstruction_not_comparable() -> None:
    results = [
        make_result("E1", "PCA", 50, 25, 0, comparable=True),
        make_result("E5", "Correlation Grouped ICA", 50, 25, 0, comparable=False),
    ]

    rows = aggregate_results(results)
    pca = next(row for row in rows if row["experiment_id"] == "E1")
    grouped = next(row for row in rows if row["experiment_id"] == "E5")

    assert pca["reconstruction_comparable"] is True
    assert grouped["reconstruction_comparable"] is False
    assert grouped["reconstruction_error_mean"] == "N/A"


def test_render_fair_report_contains_required_answers() -> None:
    rows = [make_aggregate_row(config) for config in default_configs()]
    graph_paths = {"methods_plot": "methods.png"}

    report = render_fair_report(
        label="act_100_36",
        dataset=type("Dataset", (), {"fs_hz": 987.0})(),
        aggregated_rows=rows,
        method_effect_rows=[],
        window_effect_rows=[],
        graph_paths=graph_paths,
        seeds=20,
    )

    assert "Qual" not in report
    assert "Melhor método com janela 50/25" in report
    assert "Correlation Grouped ICA não reconstrói" in report
    assert "k=3" in report


def make_result(
    experiment_id: str,
    method: str,
    window_size: int,
    step: int,
    seed: int,
    comparable: bool,
) -> RunResult:
    reconstruction = 0.1 if comparable else "N/A"
    return RunResult(
        experiment_id=experiment_id,
        method=method,
        window_size=window_size,
        step=step,
        seed=seed,
        status="ok",
        converged="yes",
        n_iter=1,
        silhouette=0.5,
        davies_bouldin=0.6,
        calinski_harabasz=10.0,
        ari_stability=1.0,
        component_stability=1.0,
        convergence_rate=1.0,
        instant_abs_corr_mean=0.1,
        instant_abs_corr_max=0.2,
        lagged_cross_corr_max=0.3,
        mutual_information_mean=0.1,
        spectral_corr_mean=0.2,
        reconstruction_error=reconstruction,
        reconstruction_comparable=comparable,
        n_windows=10,
        cluster_0_count=3,
        cluster_1_count=3,
        cluster_2_count=4,
        separation_time_s=0.01,
        feature_time_s=0.01,
        cluster_time_s=0.01,
        total_time_s=0.03,
        warnings="",
        labels=np.array([0, 0, 1, 1, 2, 2]),
        components=np.ones((6, 3)),
    )


def make_aggregate_row(config: ExperimentConfig) -> dict[str, object]:
    row: dict[str, object] = {
        "experiment_id": config.experiment_id,
        "method": config.method,
        "window_size": config.window_size,
        "step": config.step,
        "runs": 20,
        "successful_runs": 20,
        "oracle_k": 3,
        "oracle_n_components": 3,
        "reconstruction_comparable": config.method != "Correlation Grouped ICA",
    }
    metric_names = [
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
    for metric in metric_names:
        row[f"{metric}_mean"] = 0.5
        row[f"{metric}_std"] = 0.1
    if config.method == "Correlation Grouped ICA":
        row["reconstruction_error_mean"] = "N/A"
        row["reconstruction_error_std"] = "N/A"
    return row
