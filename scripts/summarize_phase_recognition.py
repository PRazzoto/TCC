from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path("results/.matplotlib").resolve())
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest


SEED = 20260810


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stratified_delta_interval(
    merged: pd.DataFrame, runs: int = 1999
) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    groups = [group for _, group in merged.groupby("stratum", sort=True)]
    estimates = np.empty(runs, dtype=np.float64)
    for run in range(runs):
        differences: list[np.ndarray] = []
        for group in groups:
            indices = rng.integers(0, len(group), size=len(group))
            phase = group["correct_evaluation_only_phase"].to_numpy(
                dtype=float
            )[indices]
            baseline = group["correct_evaluation_only_baseline"].to_numpy(
                dtype=float
            )[indices]
            differences.append(phase - baseline)
        estimates[run] = np.mean(np.concatenate(differences))
    low, high = np.quantile(estimates, (0.025, 0.975))
    return float(low), float(high)


def _load_primary(path: Path, suffix: str) -> pd.DataFrame:
    frame = pd.read_csv(path / "primary_recording_predictions.csv")
    columns = [
        "label",
        "shots",
        "stratum",
        "wifi_band",
        "number_of_users",
        "activity_evaluation_only",
        "correct_evaluation_only",
    ]
    return frame[columns].rename(
        columns={
            column: f"{column}_{suffix}"
            for column in columns
            if column not in ("label", "shots")
        }
    )


def _paired_rows(baseline: Path, phase: Path) -> pd.DataFrame:
    merged = _load_primary(baseline, "baseline").merge(
        _load_primary(phase, "phase"),
        on=["label", "shots"],
        validate="one_to_one",
    )
    merged["stratum"] = merged["stratum_baseline"]
    rows: list[dict[str, object]] = []
    for shots, group in merged.groupby("shots", sort=True):
        baseline_correct = group[
            "correct_evaluation_only_baseline"
        ].astype(bool)
        phase_correct = group["correct_evaluation_only_phase"].astype(bool)
        wins = int((~baseline_correct & phase_correct).sum())
        losses = int((baseline_correct & ~phase_correct).sum())
        interval = _stratified_delta_interval(group)
        rows.append(
            {
                "shots": int(shots),
                "recordings": int(len(group)),
                "baseline_accuracy": float(baseline_correct.mean()),
                "phase_accuracy": float(phase_correct.mean()),
                "delta": float(phase_correct.mean() - baseline_correct.mean()),
                "delta_ci_low": interval[0],
                "delta_ci_high": interval[1],
                "phase_only_correct": wins,
                "baseline_only_correct": losses,
                "mcnemar_exact_p_value": float(
                    binomtest(wins, wins + losses, 0.5).pvalue
                )
                if wins + losses
                else 1.0,
            }
        )
    return pd.DataFrame(rows)


def _calibration_comparison(baseline: Path, phase: Path) -> pd.DataFrame:
    keys = ["label", "shots", "calibration_run"]
    base = pd.read_csv(
        baseline / "calibration_sensitivity_predictions.csv"
    )[keys + ["correct_evaluation_only"]]
    candidate = pd.read_csv(
        phase / "calibration_sensitivity_predictions.csv"
    )[keys + ["correct_evaluation_only"]]
    merged = base.merge(
        candidate,
        on=keys,
        suffixes=("_baseline", "_phase"),
        validate="one_to_one",
    )
    result = (
        merged.groupby(["shots", "calibration_run"], sort=True)
        .agg(
            baseline_accuracy=("correct_evaluation_only_baseline", "mean"),
            phase_accuracy=("correct_evaluation_only_phase", "mean"),
        )
        .reset_index()
    )
    result["delta"] = (
        result["phase_accuracy"] - result["baseline_accuracy"]
    )
    return result


def _primary_accuracies(path: Path) -> dict[int, float]:
    payload = json.loads(
        (path / "inductive_recognition_summary.json").read_text(
            encoding="utf-8"
        )
    )
    return {
        int(row["shots"]): float(row["accuracy"])
        for row in payload["primary_results"]
    }


def _compare_summary_table(
    baseline: Path, phase: Path, filename: str, keys: list[str]
) -> pd.DataFrame:
    base = pd.read_csv(baseline / filename).rename(
        columns={"accuracy": "baseline_accuracy"}
    )
    candidate = pd.read_csv(phase / filename).rename(
        columns={"accuracy": "phase_accuracy"}
    )
    keep = keys + ["phase_accuracy"]
    result = base.merge(candidate[keep], on=keys, validate="one_to_one")
    result["delta"] = result["phase_accuracy"] - result["baseline_accuracy"]
    return result


def _plot_comparison(
    path: Path,
    paired: pd.DataFrame,
    factorial: pd.DataFrame,
    band: pd.DataFrame,
    calibration: pd.DataFrame,
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    width = 0.36
    x = np.arange(len(paired))
    axes[0, 0].bar(
        x - width / 2,
        100 * paired["baseline_accuracy"],
        width,
        label="Amplitude",
        color="#7f8c8d",
    )
    axes[0, 0].bar(
        x + width / 2,
        100 * paired["phase_accuracy"],
        width,
        label="Amplitude + fase",
        color="#1f77b4",
    )
    axes[0, 0].set_xticks(x, [f"{value}-shot" for value in paired["shots"]])
    axes[0, 0].set_ylabel("Acurácia (%)")
    axes[0, 0].set_title("Resultado externo principal")
    axes[0, 0].legend(frameon=False)

    x = np.arange(len(band))
    axes[0, 1].bar(
        x - width / 2,
        100 * band["baseline_accuracy"],
        width,
        color="#7f8c8d",
    )
    axes[0, 1].bar(
        x + width / 2,
        100 * band["phase_accuracy"],
        width,
        color="#1f77b4",
    )
    axes[0, 1].set_xticks(x, [f"{value:g} GHz" for value in band["wifi_band"]])
    axes[0, 1].set_ylabel("Acurácia 5-shot (%)")
    axes[0, 1].set_title("Efeito por banda")

    five = factorial.loc[factorial["shots"] == 5]
    labels = ["Amp.\nProt.", "Amp.\nLog.", "Fusão\nProt.", "Fusão\nLog."]
    axes[1, 0].bar(
        np.arange(4),
        100 * five["accuracy"],
        color=["#7f8c8d", "#bdc3c7", "#2ca02c", "#1f77b4"],
    )
    axes[1, 0].set_xticks(np.arange(4), labels)
    axes[1, 0].set_ylabel("Acurácia 5-shot (%)")
    axes[1, 0].set_title("Ablação representação × calibrador")

    values = [
        100
        * calibration.loc[calibration["shots"] == shots, "delta"].to_numpy()
        for shots in (1, 3, 5)
    ]
    axes[1, 1].boxplot(values, tick_labels=["1-shot", "3-shot", "5-shot"])
    axes[1, 1].axhline(0.0, color="black", linewidth=0.8)
    axes[1, 1].set_ylabel("Ganho da fusão (p.p.)")
    axes[1, 1].set_title("20 sorteios de calibração")
    for axis in axes.flat:
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle("Amplitude versus amplitude + fase sanitizada", weight="bold")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path("results/inductive_recognition"),
    )
    parser.add_argument(
        "--phase",
        type=Path,
        default=Path("results/phase_recognition"),
    )
    parser.add_argument(
        "--controls",
        type=Path,
        default=Path("results/phase_recognition_controls"),
    )
    parser.add_argument(
        "--development-search",
        type=Path,
        default=Path("results/phase_recognition_search_v2"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/phase_recognition_comparison"),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    paired = _paired_rows(args.baseline, args.phase)
    calibration = _calibration_comparison(args.baseline, args.phase)
    paired.to_csv(
        args.output_dir / "paired_primary_comparison.csv",
        index=False,
        lineterminator="\n",
    )
    calibration.to_csv(
        args.output_dir / "paired_calibration_runs.csv",
        index=False,
        lineterminator="\n",
    )

    cells = {
        "amplitude_prototype": args.baseline,
        "amplitude_logistic": args.controls / "amplitude_logistic",
        "fusion_prototype": args.controls / "fusion_prototype",
        "fusion_logistic_selected": args.phase,
    }
    factorial_rows = []
    for name, directory in cells.items():
        for shots, accuracy in _primary_accuracies(directory).items():
            factorial_rows.append(
                {"configuration": name, "shots": shots, "accuracy": accuracy}
            )
    factorial = pd.DataFrame(factorial_rows)
    factorial.to_csv(
        args.output_dir / "factorial_ablation.csv",
        index=False,
        lineterminator="\n",
    )
    band = _compare_summary_table(
        args.baseline, args.phase, "band_summary.csv", ["wifi_band"]
    )
    users = _compare_summary_table(
        args.baseline,
        args.phase,
        "user_count_summary.csv",
        ["number_of_users"],
    )
    activities = _compare_summary_table(
        args.baseline, args.phase, "activity_summary.csv", ["activity"]
    )
    for name, frame in (
        ("band_comparison.csv", band),
        ("user_count_comparison.csv", users),
        ("activity_comparison.csv", activities),
    ):
        frame.to_csv(
            args.output_dir / name, index=False, lineterminator="\n"
        )

    development = pd.read_csv(
        args.development_search / "candidate_summary.csv"
    ).set_index("config")
    amplitude_dev = development.loc["pca_amplitude_only_24"]
    fusion_dev = development.loc["pca_amplitude_phase_adjacent_24"]
    run_summary = (
        calibration.groupby("shots", sort=True)["delta"]
        .agg(["mean", "median", "min", "max"])
        .reset_index()
    )
    run_summary["positive_runs"] = [
        int((calibration.loc[calibration["shots"] == shots, "delta"] > 0).sum())
        for shots in run_summary["shots"]
    ]
    run_summary["total_runs"] = [
        int((calibration["shots"] == shots).sum())
        for shots in run_summary["shots"]
    ]
    run_summary.to_csv(
        args.output_dir / "calibration_delta_summary.csv",
        index=False,
        lineterminator="\n",
    )
    plot_path = args.output_dir / "phase_comparison_results.png"
    _plot_comparison(plot_path, paired, factorial, band, calibration)

    summary = {
        "status": "posthoc_external_phase_improvement_modest_not_significant",
        "development": {
            "baseline_selection_score": float(
                amplitude_dev["development_selection_score"]
            ),
            "phase_selection_score": float(
                fusion_dev["development_selection_score"]
            ),
            "baseline_ari": float(amplitude_dev["mean_raw_cluster_ari"]),
            "phase_ari": float(fusion_dev["mean_raw_cluster_ari"]),
        },
        "paired_primary": paired.to_dict(orient="records"),
        "calibration_run_deltas": run_summary.to_dict(orient="records"),
        "factorial_ablation": factorial.to_dict(orient="records"),
        "band_comparison": band.to_dict(orient="records"),
        "user_count_comparison": users.to_dict(orient="records"),
        "activity_comparison": activities.to_dict(orient="records"),
        "interpretation": (
            "Phase contributes a small, calibration-robust external gain, but "
            "the primary paired confidence intervals include zero and do not "
            "support a statistically conclusive improvement claim."
        ),
    }
    summary_path = args.output_dir / "phase_comparison_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    five = paired.loc[paired["shots"] == 5].iloc[0]
    five_runs = run_summary.loc[run_summary["shots"] == 5].iloc[0]
    factorial_five = factorial.loc[factorial["shots"] == 5].set_index(
        "configuration"
    )["accuracy"]
    report = f"""# Avaliação do uso da fase no WiMANS

## Resultado principal

A configuração escolhida somente no desenvolvimento combina amplitude e fase calibrada entre subportadoras adjacentes, seguida de PCA com 24 dimensões e uma camada logística few-shot. Nos 972 registros externos, ela obteve **{100*five['phase_accuracy']:.2f}%** em 5-shot, contra **{100*five['baseline_accuracy']:.2f}%** do baseline: ganho de **{100*five['delta']:.2f} ponto percentual**.

O intervalo pareado de 95% para essa diferença foi [{100*five['delta_ci_low']:.2f}, {100*five['delta_ci_high']:.2f}] p.p. e o teste exato de McNemar produziu p={five['mcnemar_exact_p_value']:.3f}. Portanto, o ganho é positivo e recorrente, mas pequeno e ainda não estatisticamente conclusivo.

## Ablação 2×2 em 5-shot

| Representação e calibrador | Acurácia externa |
|---|---:|
| Amplitude + protótipo (baseline) | {100*factorial_five['amplitude_prototype']:.2f}% |
| Amplitude + logística | {100*factorial_five['amplitude_logistic']:.2f}% |
| Amplitude/fase + protótipo | {100*factorial_five['fusion_prototype']:.2f}% |
| Amplitude/fase + logística (selecionado) | {100*factorial_five['fusion_logistic_selected']:.2f}% |

Mantendo o mesmo calibrador protótipo, a fase melhora o baseline em **{100*(factorial_five['fusion_prototype']-factorial_five['amplitude_prototype']):.2f} p.p.**. A logística sozinha não explica o ganho.

## Robustez à escolha dos shots

Nos {int(five_runs['total_runs'])} sorteios de calibração em 5-shot, a fusão escolhida superou o baseline em {int(five_runs['positive_runs'])}/{int(five_runs['total_runs'])} execuções. O ganho médio foi {100*five_runs['mean']:.2f} p.p., variando de {100*five_runs['min']:.2f} a {100*five_runs['max']:.2f} p.p.

## Limite da conclusão

Os resultados sustentam que a fase sanitizada contém informação complementar útil para reconhecer a atividade coletiva da gravação. Eles não demonstram identificação da atividade de cada pessoa em cenas simultâneas heterogêneas. O conjunto externo já é pós-hoc; uma nova partição nunca inspecionada seria necessária para confirmar estatisticamente o ganho.
"""
    report_path = args.output_dir / "RELATORIO-FASE-WIMANS-PT-BR.md"
    report_path.write_text(report, encoding="utf-8", newline="\n")

    artifacts = sorted(args.output_dir.glob("*"))
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "seed": SEED,
                "bootstrap_runs": 1999,
                "artifacts_sha256": {
                    path.name: _sha256(path)
                    for path in artifacts
                    if path.is_file() and path.name != "manifest.json"
                },
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(summary_path)
    print(report_path)


if __name__ == "__main__":
    main()
