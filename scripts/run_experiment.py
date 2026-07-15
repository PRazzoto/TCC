from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wimans_pipeline import (  # noqa: E402
    extract_window_features,
    find_mat_path,
    get_annotation,
    load_csi_amplitudes,
    lowpass_filter,
    separate_sources,
)


def main() -> None:
    try:
        args = parse_args()
        validate_args(args)
        run(args)
    except RuntimeError as exc:
        raise SystemExit(f"Error: {exc}") from None


def run(args: argparse.Namespace) -> None:
    mat_path = find_mat_path(args.data_dir, args.label)
    annotation = get_annotation(args.annotation_csv, args.label)

    print(f"Label: {annotation.label}")
    print(f"Environment: {annotation.environment}")
    print(f"Wi-Fi band: {annotation.wifi_band} GHz")
    print(f"Users: {annotation.number_of_users}")
    print(f"Locations: {', '.join(annotation.locations)}")
    print(f"Activities: {', '.join(annotation.activities)}")
    print(f"MAT file: {mat_path}")

    csi = load_csi_amplitudes(mat_path)
    print(f"CSI amplitudes: {csi.shape[0]} packets x {csi.shape[1]} features")

    sampling_rate_hz = args.sampling_rate_hz
    if sampling_rate_hz is None:
        sampling_rate_hz = csi.shape[0] / args.duration_seconds
    print(f"Sampling rate: {sampling_rate_hz:.2f} Hz")

    separated = separate_sources(
        csi,
        method=args.method,
        n_components=args.components,
        random_state=args.random_state,
    )
    filtered = lowpass_filter(
        separated,
        sampling_rate_hz=sampling_rate_hz,
        cutoff_hz=args.cutoff_hz,
        order=args.filter_order,
    )

    output_dir = Path(args.output_dir)
    if not args.no_plots:
        from wimans_pipeline.visualize import plot_components

        component_plot = output_dir / f"{args.label}_{args.method}_components.png"
        plot_components(
            filtered,
            title=f"{args.label} - {args.method.upper()} components",
            output_path=component_plot,
        )
        print(f"Component plot: {component_plot}")

    component_index = args.cluster_component - 1
    if component_index < 0 or component_index >= filtered.shape[1]:
        raise ValueError(f"--cluster-component must be between 1 and {filtered.shape[1]}")

    component_signal = filtered[:, component_index]
    windows = extract_window_features(
        component_signal,
        window_size=args.window_size,
        step=args.step,
    )

    kmeans = KMeans(n_clusters=args.clusters, random_state=args.random_state, n_init="auto")
    cluster_labels = kmeans.fit_predict(windows.features)
    score = silhouette_score(windows.features, cluster_labels)
    print(f"Clustered component: C{args.cluster_component}")
    print(f"Feature columns: {', '.join(windows.names)}")
    print(f"Silhouette score: {score:.3f}")

    if not args.no_plots:
        from wimans_pipeline.visualize import plot_cluster_timeline

        cluster_plot = output_dir / f"{args.label}_{args.method}_component_{args.cluster_component}_clusters.png"
        plot_cluster_timeline(
            component_signal,
            centers=windows.centers,
            labels=cluster_labels,
            step=args.step,
            title=f"{args.label} - component C{args.cluster_component} clusters",
            output_path=cluster_plot,
        )
        print(f"Cluster plot: {cluster_plot}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a WiMANS CSI separation and clustering experiment.")
    parser.add_argument("--label", default="act_100_36", help="WiMANS recording label.")
    parser.add_argument("--data-dir", default=ROOT / "data", type=Path, help="Directory containing WiMANS data.")
    parser.add_argument(
        "--annotation-csv",
        default=ROOT / "data" / "annotation.csv",
        type=Path,
        help="Path to annotation.csv.",
    )
    parser.add_argument("--method", choices=("ica", "pca"), default="ica", help="Source separation method.")
    parser.add_argument("--components", type=int, default=3, help="Number of source components.")
    parser.add_argument(
        "--duration-seconds",
        type=float,
        default=3.0,
        help="Recording duration used to estimate sampling rate when --sampling-rate-hz is omitted.",
    )
    parser.add_argument(
        "--sampling-rate-hz",
        type=float,
        default=None,
        help="Explicit sampling rate. Overrides --duration-seconds.",
    )
    parser.add_argument("--cutoff-hz", type=float, default=10.0, help="Low-pass filter cutoff.")
    parser.add_argument("--filter-order", type=int, default=4, help="Butterworth filter order.")
    parser.add_argument("--cluster-component", type=int, default=1, help="One-based component index to cluster.")
    parser.add_argument("--window-size", type=int, default=50, help="Window size in samples.")
    parser.add_argument("--step", type=int, default=25, help="Window step in samples.")
    parser.add_argument("--clusters", type=int, default=3, help="KMeans cluster count.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for ICA and KMeans.")
    parser.add_argument("--output-dir", default=ROOT / "output", type=Path, help="Directory for generated plots.")
    parser.add_argument("--no-plots", action="store_true", help="Run the numeric pipeline without matplotlib plots.")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.components <= 0:
        raise ValueError("--components must be positive")
    if args.duration_seconds <= 0:
        raise ValueError("--duration-seconds must be positive")
    if args.sampling_rate_hz is not None and args.sampling_rate_hz <= 0:
        raise ValueError("--sampling-rate-hz must be positive")
    if args.clusters < 2:
        raise ValueError("--clusters must be at least 2")
    if args.window_size <= 0:
        raise ValueError("--window-size must be positive")
    if args.step <= 0:
        raise ValueError("--step must be positive")


if __name__ == "__main__":
    main()
