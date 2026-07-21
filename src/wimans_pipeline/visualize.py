from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def plot_components(
    signals: np.ndarray,
    title: str,
    output_path: str | Path | None = None,
) -> None:
    """Plot separated source components as stacked time-series panels."""
    plt = _pyplot()
    data = np.asarray(signals)
    if data.ndim != 2:
        raise ValueError("signals must be a 2D array")

    figure, axes = plt.subplots(data.shape[1], 1, figsize=(12, 2.6 * data.shape[1]), sharex=True)
    if data.shape[1] == 1:
        axes = [axes]

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    for index, axis in enumerate(axes):
        axis.plot(data[:, index], color=colors[index % len(colors)], linewidth=1)
        axis.set_ylabel(f"C{index + 1}")
        axis.grid(alpha=0.2)

    axes[-1].set_xlabel("Sample")
    figure.suptitle(title)
    figure.tight_layout()
    _save_or_show(figure, output_path)


def plot_cluster_timeline(
    signal: np.ndarray,
    centers: np.ndarray,
    labels: np.ndarray,
    step: int,
    title: str,
    output_path: str | Path | None = None,
) -> None:
    """Plot a signal with cluster spans overlaid."""
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(12, 6))
    colors = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]

    for center, label in zip(centers, labels):
        axis.axvspan(center - step / 2, center + step / 2, color=colors[int(label) % len(colors)], alpha=0.25)

    axis.plot(signal, color="black", linewidth=0.8, alpha=0.85)
    axis.set_title(title)
    axis.set_xlabel("Sample")
    axis.set_ylabel("Amplitude")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    _save_or_show(figure, output_path)


def _save_or_show(figure: Any, output_path: str | Path | None) -> None:
    if output_path is None:
        plt = _pyplot()
        plt.show()
        return

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt = _pyplot()
    plt.close(figure)


def _pyplot() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Plotting requires matplotlib with pyplot installed. "
            "Run with --no-plots or reinstall it with: python -m pip install --force-reinstall matplotlib"
        ) from exc
    return plt
