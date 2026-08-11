from __future__ import annotations

import hashlib
import inspect
import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge, RidgeClassifier
from sklearn.metrics import adjusted_rand_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler

from .unsupervised_benchmark import (
    ACTIVITY_ORDER,
    BENCHMARK_SEED,
    extract_motion_signature,
)


FEATURE_VIEWS: dict[str, tuple[str, ...]] = {
    "motion": ("stat_", "spectrum_", "spectral_", "temporal_", "correlation_"),
    "temporal": ("stat_", "temporal_", "correlation_"),
    "spectral": ("spectrum_", "spectral_", "correlation_"),
    "full": (),
    "amplitude_only": ("amplitude__",),
    "phase_rx_only": ("phase_rx__",),
    "phase_adjacent_only": ("phase_adjacent__",),
    "phase_rx_increment_only": ("phase_rx_increment__",),
    "phase_adjacent_increment_only": ("phase_adjacent_increment__",),
    "phase_both": ("phase_rx__", "phase_adjacent__"),
    "phase_increment_both": (
        "phase_rx_increment__",
        "phase_adjacent_increment__",
    ),
    "amplitude_phase_rx": ("amplitude__", "phase_rx__"),
    "amplitude_phase_adjacent": ("amplitude__", "phase_adjacent__"),
    "amplitude_phase_both": (
        "amplitude__",
        "phase_rx__",
        "phase_adjacent__",
    ),
    "amplitude_phase_increment": (
        "amplitude__",
        "phase_rx_increment__",
        "phase_adjacent_increment__",
    ),
    "amplitude_phase_all": (
        "amplitude__",
        "phase_rx__",
        "phase_adjacent__",
        "phase_rx_increment__",
        "phase_adjacent_increment__",
    ),
}


@dataclass(frozen=True)
class EncoderConfig:
    """Configuration for a label-free, single-recording feature encoder."""

    name: str
    view: str
    kind: str
    dimensions: int
    unit_norm: bool = False
    corruption: float = 0.0
    noise: float = 0.0
    ridge: float = 1.0
    reconstruction_mix: float = 1.0
    augmentation_copies: int = 6
    whiten: bool = False


@dataclass(frozen=True)
class CalibratorConfig:
    """Small supervised naming layer placed after the label-free encoder."""

    name: str
    kind: str
    regularization: float = 1.0


@dataclass
class FittedActivityRecognizer:
    config: CalibratorConfig
    encoder: FittedInductiveEncoder
    coefficients: np.ndarray
    intercept: np.ndarray

    def decision_function(self, features: np.ndarray) -> np.ndarray:
        embedding = self.encoder.transform(features)
        if self.config.kind == "prototype":
            distances = np.sqrt(
                np.sum(
                    (
                        embedding[:, None, :]
                        - self.coefficients[None, :, :]
                    )
                    ** 2,
                    axis=2,
                )
            )
            return -distances
        if self.config.kind == "nearest":
            distances = np.sqrt(
                np.sum(
                    (
                        embedding[:, None, :]
                        - self.coefficients[None, :, :]
                    )
                    ** 2,
                    axis=2,
                )
            )
            scores = np.empty(
                (len(embedding), len(ACTIVITY_ORDER)), dtype=np.float64
            )
            neighbors = max(1, int(round(self.config.regularization)))
            example_classes = self.intercept.astype(int)
            for class_index in range(len(ACTIVITY_ORDER)):
                current = np.sort(
                    distances[:, example_classes == class_index], axis=1
                )
                scores[:, class_index] = -np.mean(
                    current[:, : min(neighbors, current.shape[1])], axis=1
                )
            return scores
        return embedding @ self.coefficients.T + self.intercept

    def predict(self, features: np.ndarray) -> dict[str, np.ndarray]:
        scores = self.decision_function(features)
        order = np.argsort(-scores, axis=1, kind="stable")
        first = scores[np.arange(len(scores)), order[:, 0]]
        second = scores[np.arange(len(scores)), order[:, 1]]
        scale = np.maximum(np.abs(first) + np.abs(second), 1e-12)
        margin = (first - second) / scale
        return {
            "activity": np.asarray(ACTIVITY_ORDER)[order[:, 0]],
            "class_index": order[:, 0].astype(int),
            "recognizer_margin": np.clip(margin, 0.0, 1.0),
        }

    def save(self, path: Path, encoder_file: str) -> None:
        np.savez_compressed(
            path,
            config_json=np.asarray(json.dumps(asdict(self.config), sort_keys=True)),
            encoder_file=np.asarray(encoder_file),
            coefficients=np.asarray(self.coefficients, dtype=np.float64),
            intercept=np.asarray(self.intercept, dtype=np.float64),
        )

    @classmethod
    def load(cls, path: Path) -> "FittedActivityRecognizer":
        with np.load(path, allow_pickle=False) as archive:
            return cls(
                config=CalibratorConfig(
                    **json.loads(str(archive["config_json"]))
                ),
                encoder=FittedInductiveEncoder.load(
                    path.with_name(str(archive["encoder_file"]))
                ),
                coefficients=archive["coefficients"].astype(np.float64),
                intercept=archive["intercept"].astype(np.float64),
            )


@dataclass
class FittedInductiveEncoder:
    """Serializable inductive encoder; transform never fits on target data."""

    config: EncoderConfig
    column_indices: np.ndarray
    scaler_center: np.ndarray
    scaler_scale: np.ndarray
    pca_components: np.ndarray | None = None
    pca_mean: np.ndarray | None = None
    pca_scale: np.ndarray | None = None
    denoising_coef: np.ndarray | None = None
    denoising_intercept: np.ndarray | None = None
    mlp_weight_0: np.ndarray | None = None
    mlp_bias_0: np.ndarray | None = None
    mlp_weight_1: np.ndarray | None = None
    mlp_bias_1: np.ndarray | None = None

    def _scaled(self, features: np.ndarray) -> np.ndarray:
        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 2:
            raise ValueError("features must be a two-dimensional array")
        selected = values[:, self.column_indices]
        scaled = (selected - self.scaler_center) / self.scaler_scale
        return np.clip(np.nan_to_num(scaled), -8.0, 8.0)

    def transform(self, features: np.ndarray) -> np.ndarray:
        """Transform any number of new recordings without target-batch refitting."""
        values = self._scaled(features)
        if self.config.kind == "denoising":
            assert self.denoising_coef is not None
            assert self.denoising_intercept is not None
            reconstructed = values @ self.denoising_coef.T + self.denoising_intercept
            mix = self.config.reconstruction_mix
            values = (1.0 - mix) * values + mix * reconstructed
        elif self.config.kind == "mlp_denoising":
            assert self.mlp_weight_0 is not None and self.mlp_bias_0 is not None
            assert self.mlp_weight_1 is not None and self.mlp_bias_1 is not None
            values = np.maximum(0.0, values @ self.mlp_weight_0 + self.mlp_bias_0)
            values = np.maximum(0.0, values @ self.mlp_weight_1 + self.mlp_bias_1)
        if self.pca_components is not None:
            assert self.pca_mean is not None
            values = (values - self.pca_mean) @ self.pca_components.T
            if self.pca_scale is not None:
                values = values / self.pca_scale
        if self.config.unit_norm:
            values = values / np.maximum(
                np.sqrt(np.sum(values**2, axis=1, keepdims=True)), 1e-12
            )
        if not np.isfinite(values).all():
            raise ValueError("encoder produced non-finite values")
        return values

    def save(self, path: Path) -> None:
        payload: dict[str, np.ndarray] = {
            "config_json": np.asarray(json.dumps(asdict(self.config), sort_keys=True)),
            "column_indices": np.asarray(self.column_indices, dtype=np.int32),
            "scaler_center": np.asarray(self.scaler_center, dtype=np.float64),
            "scaler_scale": np.asarray(self.scaler_scale, dtype=np.float64),
        }
        optional = {
            "pca_components": self.pca_components,
            "pca_mean": self.pca_mean,
            "pca_scale": self.pca_scale,
            "denoising_coef": self.denoising_coef,
            "denoising_intercept": self.denoising_intercept,
            "mlp_weight_0": self.mlp_weight_0,
            "mlp_bias_0": self.mlp_bias_0,
            "mlp_weight_1": self.mlp_weight_1,
            "mlp_bias_1": self.mlp_bias_1,
        }
        payload.update(
            {
                name: np.asarray(value, dtype=np.float64)
                for name, value in optional.items()
                if value is not None
            }
        )
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: Path) -> "FittedInductiveEncoder":
        with np.load(path, allow_pickle=False) as archive:
            config = EncoderConfig(**json.loads(str(archive["config_json"])))
            optional = {
                name: archive[name].astype(np.float64)
                if name in archive.files
                else None
                for name in (
                    "pca_components",
                    "pca_mean",
                    "pca_scale",
                    "denoising_coef",
                    "denoising_intercept",
                    "mlp_weight_0",
                    "mlp_bias_0",
                    "mlp_weight_1",
                    "mlp_bias_1",
                )
            }
            return cls(
                config=config,
                column_indices=archive["column_indices"].astype(int),
                scaler_center=archive["scaler_center"].astype(np.float64),
                scaler_scale=archive["scaler_scale"].astype(np.float64),
                **optional,
            )


def _select_columns(feature_names: Sequence[str], view: str) -> np.ndarray:
    if view not in FEATURE_VIEWS:
        raise ValueError(f"Unknown feature view: {view}")
    prefixes = FEATURE_VIEWS[view]
    if not prefixes:
        return np.arange(len(feature_names), dtype=int)
    columns = np.asarray(
        [
            index
            for index, name in enumerate(feature_names)
            if str(name).startswith(prefixes)
        ],
        dtype=int,
    )
    if len(columns) == 0:
        raise ValueError(f"Feature view {view!r} selected no columns")
    return columns


def _corrupted_copies(
    clean: np.ndarray,
    copies: int,
    corruption: float,
    noise: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if copies < 1:
        raise ValueError("augmentation_copies must be positive")
    rng = np.random.default_rng(seed)
    corrupted: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for _ in range(copies):
        values = clean.copy()
        if corruption > 0:
            mask = rng.random(values.shape) < corruption
            values[mask] = 0.0
        if noise > 0:
            values += rng.normal(0.0, noise, size=values.shape)
        corrupted.append(values)
        targets.append(clean)
    return np.vstack(corrupted), np.vstack(targets)


def fit_inductive_encoder(
    features: np.ndarray,
    feature_names: Sequence[str],
    config: EncoderConfig,
    seed: int = BENCHMARK_SEED,
) -> FittedInductiveEncoder:
    """Fit an encoder without accepting activity labels."""
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or len(values) < 3:
        raise ValueError("features must contain at least three rows")
    columns = _select_columns(feature_names, config.view)
    scaler = RobustScaler(quantile_range=(10.0, 90.0)).fit(values[:, columns])
    scale = np.where(np.asarray(scaler.scale_) > 1e-12, scaler.scale_, 1.0)
    clean = np.clip(
        np.nan_to_num((values[:, columns] - scaler.center_) / scale), -8.0, 8.0
    )
    dimensions = min(config.dimensions, clean.shape[1], len(clean) - 1)
    if dimensions < 1:
        raise ValueError("encoder dimensions collapsed to zero")

    encoder = FittedInductiveEncoder(
        config=config,
        column_indices=columns,
        scaler_center=np.asarray(scaler.center_, dtype=np.float64),
        scaler_scale=np.asarray(scale, dtype=np.float64),
    )
    representation = clean
    if config.kind == "denoising":
        corrupted, targets = _corrupted_copies(
            clean,
            config.augmentation_copies,
            config.corruption,
            config.noise,
            seed,
        )
        reconstructor = Ridge(alpha=config.ridge, fit_intercept=True).fit(
            corrupted, targets
        )
        encoder.denoising_coef = np.asarray(reconstructor.coef_, dtype=np.float64)
        encoder.denoising_intercept = np.asarray(
            reconstructor.intercept_, dtype=np.float64
        )
        reconstructed = reconstructor.predict(clean)
        representation = (
            (1.0 - config.reconstruction_mix) * clean
            + config.reconstruction_mix * reconstructed
        )
    elif config.kind == "mlp_denoising":
        corrupted, targets = _corrupted_copies(
            clean,
            config.augmentation_copies,
            config.corruption,
            config.noise,
            seed,
        )
        width = max(32, 2 * dimensions)
        model = MLPRegressor(
            hidden_layer_sizes=(width, dimensions, width),
            activation="relu",
            solver="adam",
            alpha=config.ridge,
            batch_size=min(64, len(corrupted)),
            learning_rate_init=0.003,
            max_iter=500,
            shuffle=True,
            random_state=seed,
            tol=1e-5,
            n_iter_no_change=35,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(corrupted, targets)
        encoder.mlp_weight_0 = np.asarray(model.coefs_[0], dtype=np.float64)
        encoder.mlp_bias_0 = np.asarray(model.intercepts_[0], dtype=np.float64)
        encoder.mlp_weight_1 = np.asarray(model.coefs_[1], dtype=np.float64)
        encoder.mlp_bias_1 = np.asarray(model.intercepts_[1], dtype=np.float64)
        representation = np.maximum(
            0.0, clean @ encoder.mlp_weight_0 + encoder.mlp_bias_0
        )
        representation = np.maximum(
            0.0, representation @ encoder.mlp_weight_1 + encoder.mlp_bias_1
        )
    elif config.kind != "pca":
        raise ValueError(f"Unknown encoder kind: {config.kind}")

    if config.kind != "mlp_denoising":
        pca = PCA(
            n_components=dimensions,
            svd_solver="full",
            random_state=seed,
        ).fit(representation)
        encoder.pca_components = np.asarray(pca.components_, dtype=np.float64)
        encoder.pca_mean = np.asarray(pca.mean_, dtype=np.float64)
        if config.whiten:
            encoder.pca_scale = np.sqrt(
                np.maximum(
                    np.asarray(pca.explained_variance_, dtype=np.float64),
                    1e-12,
                )
            )
    return encoder


@dataclass
class UnlabeledDomainModel:
    """Encoder and movement prototypes fitted without activity annotations."""

    encoder: FittedInductiveEncoder
    centers: np.ndarray
    training_distances: np.ndarray
    training_margins: np.ndarray
    rejection_threshold: float

    def _distances(self, features: np.ndarray) -> np.ndarray:
        embedding = self.encoder.transform(features)
        return np.sqrt(
            np.sum((embedding[:, None, :] - self.centers[None, :, :]) ** 2, axis=2)
        )

    def predict_unlabeled(self, features: np.ndarray) -> dict[str, np.ndarray]:
        """Return cluster, confidence and rejection without activity names."""
        distances = self._distances(features)
        order = np.argsort(distances, axis=1, kind="stable")
        cluster = order[:, 0]
        first = distances[np.arange(len(distances)), order[:, 0]]
        second = distances[np.arange(len(distances)), order[:, 1]]
        margin = (second - first) / np.maximum(second, 1e-12)
        distance_confidence = np.mean(
            self.training_distances[None, :] >= first[:, None], axis=1
        )
        margin_confidence = np.mean(
            self.training_margins[None, :] <= margin[:, None], axis=1
        )
        confidence = 0.5 * (distance_confidence + margin_confidence)
        return {
            "cluster": cluster.astype(int),
            "distance": first.astype(np.float64),
            "margin": margin.astype(np.float64),
            "confidence": confidence.astype(np.float64),
            "accepted": (first <= self.rejection_threshold),
        }

    def save(self, path: Path) -> None:
        encoder_path = path.with_name(path.stem + "_encoder.npz")
        self.encoder.save(encoder_path)
        np.savez_compressed(
            path,
            encoder_file=np.asarray(encoder_path.name),
            centers=np.asarray(self.centers, dtype=np.float64),
            training_distances=np.asarray(
                self.training_distances, dtype=np.float64
            ),
            training_margins=np.asarray(self.training_margins, dtype=np.float64),
            rejection_threshold=np.asarray(self.rejection_threshold),
        )

    @classmethod
    def load(cls, path: Path) -> "UnlabeledDomainModel":
        with np.load(path, allow_pickle=False) as archive:
            encoder = FittedInductiveEncoder.load(
                path.with_name(str(archive["encoder_file"]))
            )
            return cls(
                encoder=encoder,
                centers=archive["centers"].astype(np.float64),
                training_distances=archive["training_distances"].astype(
                    np.float64
                ),
                training_margins=archive["training_margins"].astype(np.float64),
                rejection_threshold=float(archive["rejection_threshold"]),
            )


def fit_unlabeled_domain_model(
    features: np.ndarray,
    feature_names: Sequence[str],
    config: EncoderConfig,
    clusters: int = 9,
    seed: int = BENCHMARK_SEED,
) -> UnlabeledDomainModel:
    """Fit encoder and clusters. The API deliberately has no label parameter."""
    encoder = fit_inductive_encoder(features, feature_names, config, seed)
    embedding = encoder.transform(features)
    if len(embedding) < clusters:
        raise ValueError("not enough recordings for requested cluster count")
    kmeans = KMeans(
        n_clusters=clusters,
        n_init=100,
        random_state=seed,
    ).fit(embedding)
    distances = np.sqrt(
        np.sum(
            (embedding[:, None, :] - kmeans.cluster_centers_[None, :, :]) ** 2,
            axis=2,
        )
    )
    ordered = np.sort(distances, axis=1)
    first = ordered[:, 0]
    margin = (ordered[:, 1] - ordered[:, 0]) / np.maximum(ordered[:, 1], 1e-12)
    return UnlabeledDomainModel(
        encoder=encoder,
        centers=np.asarray(kmeans.cluster_centers_, dtype=np.float64),
        training_distances=np.sort(first.astype(np.float64)),
        training_margins=np.sort(margin.astype(np.float64)),
        rejection_threshold=float(np.quantile(first, 0.95)),
    )


def _calibration_indices(
    labels: Sequence[str],
    shots: int,
    seed: int,
) -> np.ndarray:
    if shots < 1:
        raise ValueError("shots must be positive")
    labels_array = np.asarray(labels, dtype=str)
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    for activity in ACTIVITY_ORDER:
        candidates = np.flatnonzero(labels_array == activity)
        if len(candidates) == 0:
            raise ValueError(f"calibration has no example for {activity}")
        selected.extend(rng.permutation(candidates)[: min(shots, len(candidates))])
    return np.asarray(sorted(selected), dtype=int)


def calibrate_cluster_names(
    model: UnlabeledDomainModel,
    calibration_features: np.ndarray,
    calibration_labels: Sequence[str],
    shots: int,
    seed: int = BENCHMARK_SEED,
) -> np.ndarray:
    """Name anonymous clusters using only a small, explicit calibration set."""
    labels = np.asarray(calibration_labels, dtype=str)
    selected = _calibration_indices(labels, shots, seed)
    clusters = model.predict_unlabeled(calibration_features[selected])["cluster"]
    selected_labels = labels[selected]
    counts = np.zeros((len(model.centers), len(ACTIVITY_ORDER)), dtype=int)
    for cluster_index in range(len(model.centers)):
        for activity_index, activity in enumerate(ACTIVITY_ORDER):
            counts[cluster_index, activity_index] = int(
                np.sum(
                    (clusters == cluster_index)
                    & (selected_labels == activity)
                )
            )
    rows, columns = linear_sum_assignment(-counts)
    mapping = np.full(len(model.centers), "", dtype="<U32")
    for row, column in zip(rows, columns):
        mapping[row] = ACTIVITY_ORDER[column]
    return mapping


def apply_calibrated_model(
    model: UnlabeledDomainModel,
    mapping: np.ndarray,
    features: np.ndarray,
) -> dict[str, np.ndarray]:
    prediction = model.predict_unlabeled(features)
    prediction["activity"] = np.asarray(mapping, dtype=str)[prediction["cluster"]]
    return prediction


def calibrate_activity_prototypes(
    encoder: FittedInductiveEncoder,
    calibration_features: np.ndarray,
    calibration_labels: Sequence[str],
    shots: int,
    seed: int = BENCHMARK_SEED,
) -> np.ndarray:
    """Build named few-shot prototypes on a representation fitted without labels."""
    labels = np.asarray(calibration_labels, dtype=str)
    selected = _calibration_indices(labels, shots, seed)
    embedding = encoder.transform(calibration_features[selected])
    selected_labels = labels[selected]
    return np.stack(
        [
            np.mean(embedding[selected_labels == activity], axis=0)
            for activity in ACTIVITY_ORDER
        ]
    )


def apply_prototype_recognizer(
    model: UnlabeledDomainModel,
    prototypes: np.ndarray,
    features: np.ndarray,
) -> dict[str, np.ndarray]:
    """Recognize named activities from fixed few-shot prototypes."""
    embedding = model.encoder.transform(features)
    values = np.asarray(prototypes, dtype=np.float64)
    if values.shape != (len(ACTIVITY_ORDER), embedding.shape[1]):
        raise ValueError("prototype shape does not match the activity ontology")
    distances = np.sqrt(
        np.sum((embedding[:, None, :] - values[None, :, :]) ** 2, axis=2)
    )
    order = np.argsort(distances, axis=1, kind="stable")
    first = distances[np.arange(len(distances)), order[:, 0]]
    second = distances[np.arange(len(distances)), order[:, 1]]
    prototype_margin = (second - first) / np.maximum(second, 1e-12)
    unlabeled = model.predict_unlabeled(features)
    confidence = 0.5 * unlabeled["confidence"] + 0.5 * prototype_margin
    return {
        **unlabeled,
        "activity": np.asarray(ACTIVITY_ORDER)[order[:, 0]],
        "prototype_distance": first.astype(np.float64),
        "prototype_margin": prototype_margin.astype(np.float64),
        "confidence": np.clip(confidence, 0.0, 1.0),
    }


def calibrator_configs() -> tuple[CalibratorConfig, ...]:
    return (
        CalibratorConfig("prototype", "prototype"),
        CalibratorConfig("nearest_1", "nearest", 1.0),
        CalibratorConfig("nearest_3", "nearest", 3.0),
        CalibratorConfig("ridge_0.1", "ridge", 0.1),
        CalibratorConfig("ridge_1", "ridge", 1.0),
        CalibratorConfig("ridge_10", "ridge", 10.0),
        CalibratorConfig("logistic_0.1", "logistic", 0.1),
        CalibratorConfig("logistic_1", "logistic", 1.0),
        CalibratorConfig("logistic_10", "logistic", 10.0),
        CalibratorConfig("lda_shrinkage", "lda", 1.0),
    )


def fit_few_shot_recognizer(
    encoder: FittedInductiveEncoder,
    calibration_features: np.ndarray,
    calibration_labels: Sequence[str],
    shots: int,
    config: CalibratorConfig,
    seed: int = BENCHMARK_SEED,
) -> FittedActivityRecognizer:
    """Fit only the explicit activity-naming layer on a few labeled examples."""
    labels = np.asarray(calibration_labels, dtype=str)
    selected = _calibration_indices(labels, shots, seed)
    embedding = encoder.transform(calibration_features[selected])
    selected_labels = labels[selected]
    if config.kind == "prototype":
        coefficients = np.stack(
            [
                np.mean(embedding[selected_labels == activity], axis=0)
                for activity in ACTIVITY_ORDER
            ]
        )
        intercept = np.zeros(len(ACTIVITY_ORDER), dtype=np.float64)
    elif config.kind == "nearest":
        coefficients = embedding
        activity_indices = {
            activity: index
            for index, activity in enumerate(ACTIVITY_ORDER)
        }
        intercept = np.asarray(
            [activity_indices[label] for label in selected_labels],
            dtype=np.float64,
        )
    else:
        if config.kind == "ridge":
            estimator = RidgeClassifier(alpha=config.regularization)
        elif config.kind == "logistic":
            estimator = LogisticRegression(
                C=config.regularization,
                solver="lbfgs",
                max_iter=2000,
                random_state=seed,
            )
        elif config.kind == "lda":
            estimator = LinearDiscriminantAnalysis(
                solver="lsqr", shrinkage="auto"
            )
        else:
            raise ValueError(f"Unknown calibrator kind: {config.kind}")
        estimator.fit(embedding, selected_labels)
        class_rows = {
            str(label): index
            for index, label in enumerate(estimator.classes_.astype(str))
        }
        coefficients = np.stack(
            [
                np.asarray(estimator.coef_[class_rows[activity]], dtype=np.float64)
                for activity in ACTIVITY_ORDER
            ]
        )
        intercept = np.asarray(
            [estimator.intercept_[class_rows[activity]] for activity in ACTIVITY_ORDER],
            dtype=np.float64,
        )
    return FittedActivityRecognizer(
        config=config,
        encoder=encoder,
        coefficients=coefficients,
        intercept=intercept,
    )


def candidate_encoder_configs() -> tuple[EncoderConfig, ...]:
    configs: list[EncoderConfig] = []
    for view in ("motion", "temporal", "spectral", "full"):
        for dimensions in (4, 8, 12, 16, 24):
            configs.append(
                EncoderConfig(
                    name=f"pca_{view}_{dimensions}",
                    view=view,
                    kind="pca",
                    dimensions=dimensions,
                )
            )
    for dimensions in (8, 16):
        configs.append(
            EncoderConfig(
                name=f"pca_motion_{dimensions}_unit",
                view="motion",
                kind="pca",
                dimensions=dimensions,
                unit_norm=True,
            )
        )
    for view in ("motion", "full"):
        for dimensions in (8, 12, 16, 24):
            configs.append(
                EncoderConfig(
                    name=f"pca_{view}_{dimensions}_whiten",
                    view=view,
                    kind="pca",
                    dimensions=dimensions,
                    whiten=True,
                )
            )
    for dimensions in (4, 8, 12, 16, 24):
        for corruption in (0.10, 0.25):
            configs.append(
                EncoderConfig(
                    name=f"denoise_motion_{dimensions}_drop{int(corruption * 100)}",
                    view="motion",
                    kind="denoising",
                    dimensions=dimensions,
                    corruption=corruption,
                    noise=0.03,
                    ridge=1.0,
                    reconstruction_mix=0.75,
                )
            )
    for dimensions in (8, 16):
        for corruption in (0.10, 0.25):
            configs.append(
                EncoderConfig(
                    name=f"mlp_motion_{dimensions}_drop{int(corruption * 100)}",
                    view="motion",
                    kind="mlp_denoising",
                    dimensions=dimensions,
                    corruption=corruption,
                    noise=0.03,
                    ridge=0.001,
                    augmentation_copies=8,
                )
            )
    return tuple(configs)


def _with_domain(manifest: pd.DataFrame) -> pd.DataFrame:
    frame = manifest.copy()
    frame["domain"] = [
        f"{environment}_{float(band):.1f}ghz"
        for environment, band in zip(frame["environment"], frame["wifi_band"])
    ]
    return frame


def _domain_fold_groups(manifest: pd.DataFrame) -> dict[str, tuple[int, ...]]:
    groups: dict[str, tuple[int, ...]] = {}
    for domain, current in manifest.groupby("domain", sort=True):
        values = tuple(sorted(int(value) for value in current["group"].unique()))
        if len(values) != 3:
            raise ValueError(
                f"Development domain {domain} must contain exactly three groups; "
                f"found {values}"
            )
        groups[str(domain)] = values
    return groups


def evaluate_development_config(
    features: np.ndarray,
    feature_names: Sequence[str],
    manifest: pd.DataFrame,
    config: EncoderConfig,
    calibration_runs: int = 5,
    seed: int = BENCHMARK_SEED,
) -> list[dict[str, Any]]:
    """Group-held-out development evaluation; labels enter only calibration/scoring."""
    if calibration_runs < 1:
        raise ValueError("calibration_runs must be positive")
    frame = _with_domain(manifest)
    if len(frame) != len(features):
        raise ValueError("manifest and feature matrix lengths differ")
    fold_groups = _domain_fold_groups(frame)
    rows: list[dict[str, Any]] = []
    for fold in range(3):
        for domain_index, domain in enumerate(sorted(fold_groups)):
            domain_mask = frame["domain"].to_numpy(dtype=str) == domain
            validation_group = fold_groups[domain][fold]
            validation_mask = domain_mask & (
                frame["group"].to_numpy(dtype=int) == validation_group
            )
            training_mask = domain_mask & ~validation_mask
            train_features = np.asarray(features[training_mask], dtype=np.float64)
            validation_features = np.asarray(
                features[validation_mask], dtype=np.float64
            )
            train_labels = frame.loc[training_mask, "activity"].to_numpy(dtype=str)
            validation_labels = frame.loc[
                validation_mask, "activity"
            ].to_numpy(dtype=str)
            model = fit_unlabeled_domain_model(
                train_features,
                feature_names,
                config,
                clusters=len(ACTIVITY_ORDER),
                seed=seed + 100 * fold + domain_index,
            )
            raw_prediction = model.predict_unlabeled(validation_features)
            raw_ari = float(
                adjusted_rand_score(validation_labels, raw_prediction["cluster"])
            )
            band = float(frame.loc[validation_mask, "wifi_band"].iloc[0])
            for calibration_run in range(calibration_runs):
                for shots in (1, 3, 5):
                    calibration_seed = (
                        seed
                        + 10_000 * fold
                        + 1_000 * domain_index
                        + 100 * calibration_run
                        + shots
                    )
                    mapping = calibrate_cluster_names(
                        model,
                        train_features,
                        train_labels,
                        shots,
                        calibration_seed,
                    )
                    prediction = apply_calibrated_model(
                        model, mapping, validation_features
                    )
                    prototypes = calibrate_activity_prototypes(
                        model.encoder,
                        train_features,
                        train_labels,
                        shots,
                        calibration_seed,
                    )
                    prototype_prediction = apply_prototype_recognizer(
                        model, prototypes, validation_features
                    )
                    for recognizer, current_prediction in (
                        ("cluster_mapping", prediction),
                        ("few_shot_prototype", prototype_prediction),
                    ):
                        correct = (
                            current_prediction["activity"] == validation_labels
                        )
                        accepted = current_prediction["accepted"].astype(bool)
                        rows.append({
                            "config": config.name,
                            "recognizer": recognizer,
                            "fold": fold,
                            "domain": domain,
                            "wifi_band": band,
                            "validation_group": validation_group,
                            "calibration_run": calibration_run,
                            "requested_shots": shots,
                            "effective_shots": min(
                                shots,
                                min(
                                    int(np.sum(train_labels == activity))
                                    for activity in ACTIVITY_ORDER
                                ),
                            ),
                            "validation_recordings": int(len(validation_labels)),
                            "correct": int(np.sum(correct)),
                            "accuracy": float(np.mean(correct)),
                            "raw_cluster_ari": raw_ari,
                            "accepted": int(np.sum(accepted)),
                            "coverage": float(np.mean(accepted)),
                            "accepted_correct": int(np.sum(correct & accepted)),
                            "accepted_accuracy": float(np.mean(correct[accepted]))
                            if np.any(accepted)
                            else 0.0,
                            "median_confidence": float(np.median(
                                current_prediction["confidence"]
                            )),
                        })
    return rows


def _summarize_candidate(rows: pd.DataFrame, config: EncoderConfig) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "config": config.name,
        "kind": config.kind,
        "view": config.view,
        "dimensions": config.dimensions,
        "unit_norm": config.unit_norm,
        "corruption": config.corruption,
        "noise": config.noise,
    }
    for recognizer in ("cluster_mapping", "few_shot_prototype"):
        prefix = "cluster" if recognizer == "cluster_mapping" else "prototype"
        current = rows.loc[rows["recognizer"] == recognizer]
        for shots in (1, 3, 5):
            selected = current.loc[current["requested_shots"] == shots]
            summary[f"{prefix}_accuracy_{shots}shot"] = float(
                selected["correct"].sum()
                / selected["validation_recordings"].sum()
            )
            summary[f"{prefix}_median_domain_accuracy_{shots}shot"] = float(
                selected["accuracy"].median()
            )
    three = rows.loc[
        (rows["requested_shots"] == 3)
        & (rows["recognizer"] == "few_shot_prototype")
    ]
    band24 = three.loc[three["wifi_band"] == 2.4]
    per_domain = three.groupby("domain", sort=True).apply(
        lambda group: group["correct"].sum() / group["validation_recordings"].sum(),
        include_groups=False,
    )
    summary["prototype_accuracy_3shot_2_4ghz"] = float(
        band24["correct"].sum() / band24["validation_recordings"].sum()
    )
    summary["prototype_minimum_domain_accuracy_3shot"] = float(per_domain.min())
    summary["prototype_std_domain_accuracy_3shot"] = float(per_domain.std(ddof=0))
    summary["mean_raw_cluster_ari"] = float(
        rows.loc[
            (rows["requested_shots"] == 3)
            & (rows["recognizer"] == "cluster_mapping"),
            "raw_cluster_ari",
        ].mean()
    )
    summary["mean_rejection_coverage"] = float(three["coverage"].mean())
    summary["development_selection_score"] = float(
        summary["prototype_accuracy_3shot"]
        + 0.20 * summary["prototype_accuracy_1shot"]
        + 0.20 * summary["prototype_accuracy_3shot_2_4ghz"]
        + 0.10 * summary["mean_raw_cluster_ari"]
        + 0.05 * summary["prototype_minimum_domain_accuracy_3shot"]
        - 0.05 * summary["prototype_std_domain_accuracy_3shot"]
    )
    return summary


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def search_inductive_recognition(
    feature_matrix: Path,
    selection_csv: Path,
    output_dir: Path,
    configs: Iterable[EncoderConfig] | None = None,
    calibration_runs: int = 5,
    seed: int = BENCHMARK_SEED,
) -> dict[str, Path]:
    """Select an inductive configuration on development data only."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(feature_matrix, allow_pickle=False) as archive:
        labels_key = "recording_labels" if "recording_labels" in archive.files else "labels"
        recording_labels = archive[labels_key].astype(str)
        features = archive["features"].astype(np.float64)
        feature_names = archive["feature_names"].astype(str)
    manifest = (
        pd.read_csv(selection_csv)
        .set_index("label")
        .loc[recording_labels]
        .reset_index()
    )
    candidates = tuple(configs) if configs is not None else candidate_encoder_configs()
    detail_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, str]] = []
    for config in candidates:
        try:
            current = evaluate_development_config(
                features,
                feature_names,
                manifest,
                config,
                calibration_runs,
                seed,
            )
            frame = pd.DataFrame(current)
            detail_rows.extend(current)
            summary_rows.append(_summarize_candidate(frame, config))
        except Exception as exc:  # preserve the full deterministic search ledger
            failure_rows.append(
                {
                    "config": config.name,
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                }
            )
    if not summary_rows:
        raise RuntimeError("all inductive recognition candidates failed")
    summary = pd.DataFrame(summary_rows).sort_values(
        ["development_selection_score", "config"],
        ascending=[False, True],
    )
    detail = pd.DataFrame(detail_rows).sort_values(
        [
            "config",
            "recognizer",
            "fold",
            "domain",
            "calibration_run",
            "requested_shots",
        ]
    )
    detail_path = output_dir / "development_cv_results.csv"
    summary_path = output_dir / "candidate_summary.csv"
    failures_path = output_dir / "candidate_failures.csv"
    detail.to_csv(detail_path, index=False, lineterminator="\n")
    summary.to_csv(summary_path, index=False, lineterminator="\n")
    pd.DataFrame(
        failure_rows, columns=("config", "exception_type", "message")
    ).to_csv(failures_path, index=False, lineterminator="\n")
    chosen_name = str(summary.iloc[0]["config"])
    chosen = next(config for config in candidates if config.name == chosen_name)
    manifest_path = output_dir / "search_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "study": "development-only inductive recognition selection",
                "development_recordings": int(len(features)),
                "candidate_count": int(len(candidates)),
                "successful_candidates": int(len(summary)),
                "calibration_runs": calibration_runs,
                "folds": 3,
                "held_out_unit": "participant group within room/band domain",
                "chosen_config": asdict(chosen),
                "selection_formula": (
                    "prototype_acc3 + .20*prototype_acc1 "
                    "+ .20*prototype_acc3_2.4 + .10*raw_ari "
                    "+ .05*min_domain_acc3 - .05*sd_domain_acc3"
                ),
                "labels_used_for_encoder_or_clustering": False,
                "labels_used_for_calibration_and_development_ranking": True,
                "previous_972_recording_holdout_accessed": False,
                "feature_matrix_sha256": _file_sha256(feature_matrix),
                "selection_csv_sha256": _file_sha256(selection_csv),
                "fit_function_parameters": list(
                    inspect.signature(fit_unlabeled_domain_model).parameters
                ),
                "seed": seed,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "summary": summary_path,
        "details": detail_path,
        "failures": failures_path,
        "manifest": manifest_path,
    }


def search_few_shot_calibrators(
    feature_matrix: Path,
    selection_csv: Path,
    output_dir: Path,
    encoder_config: EncoderConfig,
    configs: Iterable[CalibratorConfig] | None = None,
    calibration_runs: int = 10,
    seed: int = BENCHMARK_SEED,
) -> dict[str, Path]:
    """Choose the small naming layer without consulting the old holdout."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(feature_matrix, allow_pickle=False) as archive:
        labels_key = (
            "recording_labels"
            if "recording_labels" in archive.files
            else "labels"
        )
        recording_labels = archive[labels_key].astype(str)
        features = archive["features"].astype(np.float64)
        feature_names = archive["feature_names"].astype(str)
    manifest = (
        pd.read_csv(selection_csv)
        .set_index("label")
        .loc[recording_labels]
        .reset_index()
    )
    frame = _with_domain(manifest)
    fold_groups = _domain_fold_groups(frame)
    candidates = tuple(configs) if configs is not None else calibrator_configs()
    detail_rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for fold in range(3):
        for domain_index, domain in enumerate(sorted(fold_groups)):
            domain_mask = frame["domain"].to_numpy(dtype=str) == domain
            validation_group = fold_groups[domain][fold]
            validation_mask = domain_mask & (
                frame["group"].to_numpy(dtype=int) == validation_group
            )
            training_mask = domain_mask & ~validation_mask
            train_features = features[training_mask]
            validation_features = features[validation_mask]
            train_labels = frame.loc[training_mask, "activity"].to_numpy(dtype=str)
            validation_labels = frame.loc[
                validation_mask, "activity"
            ].to_numpy(dtype=str)
            model = fit_unlabeled_domain_model(
                train_features,
                feature_names,
                encoder_config,
                clusters=len(ACTIVITY_ORDER),
                seed=seed + 100 * fold + domain_index,
            )
            unlabeled = model.predict_unlabeled(validation_features)
            for calibration_run in range(calibration_runs):
                for shots in (1, 3, 5):
                    calibration_seed = (
                        seed
                        + 10_000 * fold
                        + 1_000 * domain_index
                        + 100 * calibration_run
                        + shots
                    )
                    for calibrator in candidates:
                        try:
                            recognizer = fit_few_shot_recognizer(
                                model.encoder,
                                train_features,
                                train_labels,
                                shots,
                                calibrator,
                                calibration_seed,
                            )
                            prediction = recognizer.predict(validation_features)
                            correct = (
                                prediction["activity"] == validation_labels
                            )
                            combined_confidence = (
                                0.5 * unlabeled["confidence"]
                                + 0.5 * prediction["recognizer_margin"]
                            )
                            accepted = unlabeled["accepted"].astype(bool)
                            detail_rows.append(
                                {
                                    "calibrator": calibrator.name,
                                    "kind": calibrator.kind,
                                    "regularization": calibrator.regularization,
                                    "fold": fold,
                                    "domain": domain,
                                    "wifi_band": float(
                                        frame.loc[
                                            validation_mask, "wifi_band"
                                        ].iloc[0]
                                    ),
                                    "validation_group": validation_group,
                                    "calibration_run": calibration_run,
                                    "requested_shots": shots,
                                    "effective_shots": min(
                                        shots,
                                        min(
                                            int(
                                                np.sum(
                                                    train_labels == activity
                                                )
                                            )
                                            for activity in ACTIVITY_ORDER
                                        ),
                                    ),
                                    "validation_recordings": int(
                                        len(validation_labels)
                                    ),
                                    "correct": int(np.sum(correct)),
                                    "accuracy": float(np.mean(correct)),
                                    "coverage": float(np.mean(accepted)),
                                    "accepted_correct": int(
                                        np.sum(correct & accepted)
                                    ),
                                    "accepted": int(np.sum(accepted)),
                                    "accepted_accuracy": float(
                                        np.mean(correct[accepted])
                                    )
                                    if np.any(accepted)
                                    else 0.0,
                                    "median_confidence": float(
                                        np.median(combined_confidence)
                                    ),
                                }
                            )
                        except Exception as exc:
                            failures.append(
                                {
                                    "calibrator": calibrator.name,
                                    "fold": str(fold),
                                    "domain": domain,
                                    "calibration_run": str(calibration_run),
                                    "shots": str(shots),
                                    "exception_type": type(exc).__name__,
                                    "message": str(exc),
                                }
                            )
    detail = pd.DataFrame(detail_rows)
    summaries: list[dict[str, Any]] = []
    for calibrator in candidates:
        current = detail.loc[detail["calibrator"] == calibrator.name]
        if current.empty:
            continue
        row: dict[str, Any] = {
            "calibrator": calibrator.name,
            "kind": calibrator.kind,
            "regularization": calibrator.regularization,
        }
        complete = True
        for shots in (1, 3, 5):
            selected = current.loc[current["requested_shots"] == shots]
            if selected.empty:
                complete = False
                break
            row[f"accuracy_{shots}shot"] = float(
                selected["correct"].sum()
                / selected["validation_recordings"].sum()
            )
        if not complete:
            continue
        three = current.loc[current["requested_shots"] == 3]
        band24 = three.loc[three["wifi_band"] == 2.4]
        domain_accuracy = three.groupby("domain", sort=True).apply(
            lambda group: group["correct"].sum()
            / group["validation_recordings"].sum(),
            include_groups=False,
        )
        row["accuracy_3shot_2_4ghz"] = float(
            band24["correct"].sum() / band24["validation_recordings"].sum()
        )
        row["minimum_domain_accuracy_3shot"] = float(domain_accuracy.min())
        row["std_domain_accuracy_3shot"] = float(
            domain_accuracy.std(ddof=0)
        )
        row["selection_score"] = float(
            row["accuracy_3shot"]
            + 0.20 * row["accuracy_1shot"]
            + 0.20 * row["accuracy_3shot_2_4ghz"]
            + 0.05 * row["minimum_domain_accuracy_3shot"]
            - 0.05 * row["std_domain_accuracy_3shot"]
        )
        summaries.append(row)
    if not summaries:
        raise RuntimeError("all few-shot calibrators failed")
    summary = pd.DataFrame(summaries).sort_values(
        ["selection_score", "calibrator"], ascending=[False, True]
    )
    detail = detail.sort_values(
        [
            "calibrator",
            "fold",
            "domain",
            "calibration_run",
            "requested_shots",
        ]
    )
    detail_path = output_dir / "calibrator_cv_results.csv"
    summary_path = output_dir / "calibrator_summary.csv"
    failure_path = output_dir / "calibrator_failures.csv"
    detail.to_csv(detail_path, index=False, lineterminator="\n")
    summary.to_csv(summary_path, index=False, lineterminator="\n")
    pd.DataFrame(
        failures,
        columns=(
            "calibrator",
            "fold",
            "domain",
            "calibration_run",
            "shots",
            "exception_type",
            "message",
        ),
    ).to_csv(failure_path, index=False, lineterminator="\n")
    chosen_name = str(summary.iloc[0]["calibrator"])
    chosen = next(
        calibrator for calibrator in candidates if calibrator.name == chosen_name
    )
    manifest_path = output_dir / "calibrator_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "study": "development-only few-shot naming-layer selection",
                "encoder_config_frozen_before_calibrator_search": asdict(
                    encoder_config
                ),
                "candidate_count": len(candidates),
                "successful_complete_candidates": len(summary),
                "chosen_calibrator": asdict(chosen),
                "calibration_runs": calibration_runs,
                "folds": 3,
                "held_out_unit": "participant group within room/band domain",
                "selection_formula": (
                    "acc3 + .20*acc1 + .20*acc3_2.4 "
                    "+ .05*min_domain_acc3 - .05*sd_domain_acc3"
                ),
                "labels_used_for_encoder_or_clustering": False,
                "labels_used_only_in_few_shot_calibration_and_ranking": True,
                "previous_972_recording_holdout_accessed": False,
                "feature_matrix_sha256": _file_sha256(feature_matrix),
                "selection_csv_sha256": _file_sha256(selection_csv),
                "seed": seed,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "summary": summary_path,
        "details": detail_path,
        "failures": failure_path,
        "manifest": manifest_path,
    }


def search_recognition_scope(
    feature_matrix: Path,
    selection_csv: Path,
    output_dir: Path,
    encoder_config: EncoderConfig,
    calibrator_config: CalibratorConfig,
    calibration_runs: int = 10,
    seed: int = BENCHMARK_SEED,
) -> dict[str, Path]:
    """Compare per-domain and global inductive deployment scopes on development."""
    output_dir.mkdir(parents=True, exist_ok=True)
    features, feature_names, frame = _load_feature_archive(
        feature_matrix, selection_csv
    )
    fold_groups = _domain_fold_groups(frame)
    scopes = (
        "per_domain",
        "global_encoder_domain_calibration",
        "global_encoder_global_calibration",
    )
    rows: list[dict[str, Any]] = []
    for fold in range(3):
        validation_mask = np.zeros(len(frame), dtype=bool)
        for domain in sorted(fold_groups):
            domain_mask = frame["domain"].to_numpy(dtype=str) == domain
            validation_mask |= domain_mask & (
                frame["group"].to_numpy(dtype=int) == fold_groups[domain][fold]
            )
        training_mask = ~validation_mask
        global_model = fit_unlabeled_domain_model(
            features[training_mask],
            feature_names,
            encoder_config,
            clusters=len(ACTIVITY_ORDER),
            seed=seed + fold,
        )
        global_labels = frame.loc[training_mask, "activity"].to_numpy(dtype=str)
        for scope in scopes:
            for domain_index, domain in enumerate(sorted(fold_groups)):
                domain_mask = frame["domain"].to_numpy(dtype=str) == domain
                current_train = training_mask & domain_mask
                current_validation = validation_mask & domain_mask
                if scope == "per_domain":
                    model = fit_unlabeled_domain_model(
                        features[current_train],
                        feature_names,
                        encoder_config,
                        clusters=len(ACTIVITY_ORDER),
                        seed=seed + 100 * fold + domain_index,
                    )
                    calibration_features = features[current_train]
                    calibration_labels = frame.loc[
                        current_train, "activity"
                    ].to_numpy(dtype=str)
                elif scope == "global_encoder_domain_calibration":
                    model = global_model
                    calibration_features = features[current_train]
                    calibration_labels = frame.loc[
                        current_train, "activity"
                    ].to_numpy(dtype=str)
                else:
                    model = global_model
                    calibration_features = features[training_mask]
                    calibration_labels = global_labels
                truth = frame.loc[
                    current_validation, "activity"
                ].to_numpy(dtype=str)
                for calibration_run in range(calibration_runs):
                    for shots in (1, 3, 5):
                        calibration_seed = (
                            seed
                            + 100_000 * fold
                            + 10_000 * domain_index
                            + 100 * calibration_run
                            + shots
                        )
                        recognizer = fit_few_shot_recognizer(
                            model.encoder,
                            calibration_features,
                            calibration_labels,
                            shots,
                            calibrator_config,
                            calibration_seed,
                        )
                        prediction = recognizer.predict(
                            features[current_validation]
                        )
                        correct = prediction["activity"] == truth
                        rows.append(
                            {
                                "scope": scope,
                                "fold": fold,
                                "domain": domain,
                                "wifi_band": float(
                                    frame.loc[
                                        current_validation, "wifi_band"
                                    ].iloc[0]
                                ),
                                "calibration_run": calibration_run,
                                "shots": shots,
                                "recordings": int(len(truth)),
                                "correct": int(np.sum(correct)),
                                "accuracy": float(np.mean(correct)),
                            }
                        )
    detail = pd.DataFrame(rows)
    summaries: list[dict[str, Any]] = []
    for scope in scopes:
        current = detail.loc[detail["scope"] == scope]
        row: dict[str, Any] = {"scope": scope}
        for shots in (1, 3, 5):
            selected = current.loc[current["shots"] == shots]
            row[f"accuracy_{shots}shot"] = float(
                selected["correct"].sum() / selected["recordings"].sum()
            )
        three = current.loc[current["shots"] == 3]
        band24 = three.loc[three["wifi_band"] == 2.4]
        domains = three.groupby("domain", sort=True).apply(
            lambda group: group["correct"].sum() / group["recordings"].sum(),
            include_groups=False,
        )
        row["accuracy_3shot_2_4ghz"] = float(
            band24["correct"].sum() / band24["recordings"].sum()
        )
        row["minimum_domain_accuracy_3shot"] = float(domains.min())
        row["std_domain_accuracy_3shot"] = float(domains.std(ddof=0))
        row["selection_score"] = float(
            row["accuracy_3shot"]
            + 0.20 * row["accuracy_1shot"]
            + 0.20 * row["accuracy_3shot_2_4ghz"]
            + 0.05 * row["minimum_domain_accuracy_3shot"]
            - 0.05 * row["std_domain_accuracy_3shot"]
        )
        summaries.append(row)
    summary = pd.DataFrame(summaries).sort_values(
        ["selection_score", "scope"], ascending=[False, True]
    )
    detail_path = output_dir / "scope_cv_results.csv"
    summary_path = output_dir / "scope_summary.csv"
    detail.sort_values(
        ["scope", "fold", "domain", "calibration_run", "shots"]
    ).to_csv(detail_path, index=False, lineterminator="\n")
    summary.to_csv(summary_path, index=False, lineterminator="\n")
    manifest_path = output_dir / "scope_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "study": "development-only inductive deployment-scope selection",
                "encoder_config_frozen": asdict(encoder_config),
                "calibrator_config_frozen": asdict(calibrator_config),
                "chosen_scope": str(summary.iloc[0]["scope"]),
                "candidate_scopes": list(scopes),
                "calibration_runs": calibration_runs,
                "selection_formula": (
                    "acc3 + .20*acc1 + .20*acc3_2.4 "
                    "+ .05*min_domain_acc3 - .05*sd_domain_acc3"
                ),
                "labels_used_for_encoder_or_clustering": False,
                "labels_used_only_in_few_shot_calibration_and_ranking": True,
                "previous_972_recording_holdout_accessed": False,
                "feature_matrix_sha256": _file_sha256(feature_matrix),
                "selection_csv_sha256": _file_sha256(selection_csv),
                "seed": seed,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "summary": summary_path,
        "details": detail_path,
        "manifest": manifest_path,
    }


def evaluate_open_set_development(
    feature_matrix: Path,
    selection_csv: Path,
    output_dir: Path,
    encoder_config: EncoderConfig,
    seed: int = BENCHMARK_SEED,
) -> dict[str, Path]:
    """Measure unknown-activity rejection using development groups only.

    Each activity is removed from model fitting in turn. The label is used only
    to define the leave-one-activity-out protocol and score it; neither the
    encoder nor K-Means receives a label array.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    features, feature_names, frame = _load_feature_archive(
        feature_matrix, selection_csv
    )
    fold_groups = _domain_fold_groups(frame)
    rows: list[dict[str, Any]] = []
    for domain_index, domain in enumerate(sorted(fold_groups)):
        domain_mask = frame["domain"].to_numpy(dtype=str) == domain
        labels = frame["activity"].to_numpy(dtype=str)
        groups = frame["group"].to_numpy(dtype=int)
        for fold, validation_group in enumerate(fold_groups[domain]):
            validation_mask = domain_mask & (groups == validation_group)
            for activity_index, unknown_activity in enumerate(ACTIVITY_ORDER):
                training_mask = (
                    domain_mask
                    & (groups != validation_group)
                    & (labels != unknown_activity)
                )
                model = fit_unlabeled_domain_model(
                    features[training_mask],
                    feature_names,
                    encoder_config,
                    clusters=len(ACTIVITY_ORDER) - 1,
                    seed=seed
                    + 10_000 * domain_index
                    + 100 * fold
                    + activity_index,
                )
                prediction = model.predict_unlabeled(
                    features[validation_mask]
                )
                truth = labels[validation_mask]
                for local_index, frame_index in enumerate(
                    np.flatnonzero(validation_mask)
                ):
                    is_unknown = truth[local_index] == unknown_activity
                    rejected = not bool(prediction["accepted"][local_index])
                    rows.append(
                        {
                            "domain": domain,
                            "wifi_band": float(
                                frame.iloc[frame_index]["wifi_band"]
                            ),
                            "fold": fold,
                            "validation_group": int(validation_group),
                            "unknown_activity": unknown_activity,
                            "label": frame.iloc[frame_index]["label"],
                            "activity_evaluation_only": truth[local_index],
                            "is_unknown_evaluation_only": bool(is_unknown),
                            "rejected": rejected,
                            "open_set_correct_evaluation_only": bool(
                                rejected if is_unknown else not rejected
                            ),
                            "confidence": float(
                                prediction["confidence"][local_index]
                            ),
                            "distance": float(
                                prediction["distance"][local_index]
                            ),
                        }
                    )
    details = pd.DataFrame(rows)
    unknown = details.loc[details["is_unknown_evaluation_only"]]
    known = details.loc[~details["is_unknown_evaluation_only"]]
    unknown_recall = float(unknown["rejected"].mean())
    known_recall = float((~known["rejected"]).mean())
    summary = {
        "study": "development-only leave-one-activity-out open-set rejection",
        "protocol": (
            "one activity omitted from fitting, one participant group held out; "
            "fixed 95th-percentile training-distance rejection threshold"
        ),
        "domains": int(details["domain"].nunique()),
        "activity_omissions": int(len(ACTIVITY_ORDER)),
        "folds_per_domain": 3,
        "scored_recordings_with_repetitions": int(len(details)),
        "unknown_activity_recall": unknown_recall,
        "known_activity_recall": known_recall,
        "balanced_open_set_accuracy": float(
            0.5 * (unknown_recall + known_recall)
        ),
        "unknown_mean_confidence": float(unknown["confidence"].mean()),
        "known_mean_confidence": float(known["confidence"].mean()),
        "labels_used_for_encoder_or_clustering": False,
        "labels_used_only_to_define_and_score_open_set_protocol": True,
        "previous_972_recording_holdout_accessed": False,
        "feature_matrix_sha256": _file_sha256(feature_matrix),
        "selection_csv_sha256": _file_sha256(selection_csv),
        "encoder_config_frozen": asdict(encoder_config),
        "seed": seed,
    }
    detail_path = output_dir / "open_set_development_predictions.csv"
    summary_path = output_dir / "open_set_development_summary.json"
    details.sort_values(
        ["domain", "fold", "unknown_activity", "label"]
    ).to_csv(detail_path, index=False, lineterminator="\n")
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {"details": detail_path, "summary": summary_path}


def simulate_packet_loss(
    amplitudes: np.ndarray,
    fraction: float,
    mode: str,
    seed: int = BENCHMARK_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Mask packet rows with NaN for deterministic robustness evaluation."""
    values = np.asarray(amplitudes, dtype=np.float64)
    if values.ndim != 4:
        raise ValueError("amplitudes must be a four-dimensional array")
    if not 0.0 <= fraction < 1.0:
        raise ValueError("fraction must be in [0, 1)")
    if mode not in {"random", "contiguous"}:
        raise ValueError("mode must be 'random' or 'contiguous'")
    count = int(np.floor(len(values) * fraction))
    mask = np.zeros(len(values), dtype=bool)
    if count:
        rng = np.random.default_rng(seed)
        if mode == "random":
            mask[rng.choice(len(values), size=count, replace=False)] = True
        else:
            start = int(rng.integers(0, len(values) - count + 1))
            mask[start : start + count] = True
    corrupted = values.copy()
    corrupted[mask] = np.nan
    return corrupted, mask


def assess_csi_quality(amplitudes: np.ndarray) -> dict[str, float | int]:
    """Return label-free recording-quality indicators without altering CSI."""
    values = np.asarray(amplitudes)
    if values.ndim != 4 or values.shape[1:] != (3, 3, 30):
        raise ValueError(
            "expected CSI amplitude shape (time, 3, 3, 30)"
        )
    finite = np.isfinite(values)
    positive = finite & (values > 0)
    row_invalid = ~np.all(positive.reshape(len(values), -1), axis=1)
    return {
        "packet_rows": int(len(values)),
        "invalid_value_fraction": float(np.mean(~finite)),
        "nonpositive_or_invalid_value_fraction": float(np.mean(~positive)),
        "affected_packet_row_fraction": float(np.mean(row_invalid)),
    }


def predict_inductive_recording(
    amplitudes: np.ndarray,
    model: UnlabeledDomainModel,
    recognizer: FittedActivityRecognizer,
) -> dict[str, Any]:
    """Recognize one recording with frozen models and no target-batch refit."""
    vector, _ = extract_motion_signature(amplitudes)
    features = vector[None, :]
    model_embedding = model.encoder.transform(features)
    recognizer_embedding = recognizer.encoder.transform(features)
    if not np.allclose(model_embedding, recognizer_embedding):
        raise ValueError("unlabeled model and recognizer encoders differ")
    unlabeled = model.predict_unlabeled(features)
    named = recognizer.predict(features)
    confidence = float(
        np.clip(
            0.5 * unlabeled["confidence"][0]
            + 0.5 * named["recognizer_margin"][0],
            0.0,
            1.0,
        )
    )
    accepted = bool(unlabeled["accepted"][0])
    return {
        "candidate_activity": str(named["activity"][0]),
        "decision": "recognized" if accepted else "uncertain",
        "confidence": confidence,
        "unlabeled_confidence": float(unlabeled["confidence"][0]),
        "recognizer_margin": float(named["recognizer_margin"][0]),
        "anonymous_cluster": int(unlabeled["cluster"][0]),
        "distance": float(unlabeled["distance"][0]),
        "quality": assess_csi_quality(amplitudes),
        "warning": (
            "Open-set rejection is experimental; keep the candidate activity "
            "for audit even when decision is uncertain."
        ),
    }


def evaluate_packet_loss_development(
    feature_matrix: Path,
    selection_csv: Path,
    output_dir: Path,
    encoder_config: EncoderConfig,
    calibrator_config: CalibratorConfig,
    seed: int = BENCHMARK_SEED,
) -> dict[str, Path]:
    """Re-extract representative development recordings after packet masking."""
    output_dir.mkdir(parents=True, exist_ok=True)
    features, feature_names, frame = _load_feature_archive(
        feature_matrix, selection_csv
    )
    rows: list[dict[str, Any]] = []
    subset_root = selection_csv.parent
    settings: tuple[tuple[str, float], ...] = (
        ("clean", 0.0),
        ("random", 0.10),
        ("random", 0.25),
        ("contiguous", 0.10),
        ("contiguous", 0.25),
    )
    for domain_index, domain in enumerate(
        sorted(frame["domain"].unique())
    ):
        domain_mask = frame["domain"].to_numpy(dtype=str) == domain
        domain_groups = sorted(
            frame.loc[domain_mask, "group"].astype(int).unique()
        )
        validation_group = domain_groups[-1]
        validation_mask = domain_mask & (
            frame["group"].to_numpy(dtype=int) == validation_group
        )
        training_mask = domain_mask & ~validation_mask
        train_features = features[training_mask]
        train_labels = frame.loc[
            training_mask, "activity"
        ].to_numpy(dtype=str)
        model = fit_unlabeled_domain_model(
            train_features,
            feature_names,
            encoder_config,
            clusters=len(ACTIVITY_ORDER),
            seed=seed + domain_index,
        )
        recognizer = fit_few_shot_recognizer(
            model.encoder,
            train_features,
            train_labels,
            shots=5,
            config=calibrator_config,
            seed=seed + 10_000 * domain_index + 5,
        )
        domain_frame = frame.loc[validation_mask]
        for activity_index, activity in enumerate(ACTIVITY_ORDER):
            metadata = (
                domain_frame.loc[domain_frame["activity"] == activity]
                .sort_values("label")
                .iloc[0]
            )
            source = subset_root / str(metadata["relative_path"])
            amplitudes = np.load(source, allow_pickle=False)
            clean_vector, clean_names = extract_motion_signature(amplitudes)
            if not np.array_equal(np.asarray(clean_names), feature_names):
                raise ValueError("re-extracted feature names differ")
            archive_index = int(
                frame.index[frame["label"] == metadata["label"]][0]
            )
            if not np.allclose(
                clean_vector, features[archive_index], rtol=1e-10, atol=1e-12
            ):
                raise ValueError(
                    f"clean re-extraction differs for {metadata['label']}"
                )
            clean_prediction = str(
                recognizer.predict(clean_vector[None, :])["activity"][0]
            )
            for setting_index, (mode, fraction) in enumerate(settings):
                if fraction == 0.0:
                    vector = clean_vector
                    lost = 0
                else:
                    corrupted, packet_mask = simulate_packet_loss(
                        amplitudes,
                        fraction,
                        mode,
                        seed=seed
                        + 100_000 * domain_index
                        + 1_000 * activity_index
                        + setting_index,
                    )
                    vector, current_names = extract_motion_signature(corrupted)
                    if tuple(current_names) != tuple(clean_names):
                        raise ValueError("corruption changed feature schema")
                    lost = int(packet_mask.sum())
                unlabeled = model.predict_unlabeled(vector[None, :])
                named = recognizer.predict(vector[None, :])
                prediction = str(named["activity"][0])
                confidence = float(
                    np.clip(
                        0.5 * unlabeled["confidence"][0]
                        + 0.5 * named["recognizer_margin"][0],
                        0.0,
                        1.0,
                    )
                )
                rows.append(
                    {
                        "domain": domain,
                        "wifi_band": float(metadata["wifi_band"]),
                        "validation_group": int(validation_group),
                        "label": metadata["label"],
                        "activity_evaluation_only": activity,
                        "loss_mode": mode,
                        "loss_fraction": fraction,
                        "packets": int(len(amplitudes)),
                        "lost_packets": lost,
                        "predicted_activity": prediction,
                        "correct_evaluation_only": prediction == activity,
                        "clean_prediction": clean_prediction,
                        "prediction_agrees_with_clean": (
                            prediction == clean_prediction
                        ),
                        "confidence": confidence,
                    }
                )
    details = pd.DataFrame(rows)
    summary_rows = [
        {
            "loss_mode": mode,
            "loss_fraction": float(fraction),
            "recordings": int(len(group)),
            "activity_accuracy": float(
                group["correct_evaluation_only"].mean()
            ),
            "prediction_agreement_with_clean": float(
                group["prediction_agrees_with_clean"].mean()
            ),
            "mean_confidence": float(group["confidence"].mean()),
        }
        for (mode, fraction), group in details.groupby(
            ["loss_mode", "loss_fraction"], sort=True
        )
    ]
    summary = {
        "study": "development-only deterministic packet-loss stress test",
        "representative_recordings": int(details["label"].nunique()),
        "selection": (
            "one recording per activity/domain from a participant group held "
            "out of encoder, cluster and five-shot calibration fitting"
        ),
        "loss_settings": summary_rows,
        "missingness_model": (
            "entire CSI packet rows replaced by NaN, then the unchanged feature "
            "extractor performs its existing channel-median imputation"
        ),
        "limitation": (
            "WiMANS amplitude arrays contain no packet timestamps or explicit "
            "capture-loss mask, so random and contiguous missingness are simulated"
        ),
        "labels_used_for_encoder_or_clustering": False,
        "previous_972_recording_holdout_accessed": False,
        "feature_matrix_sha256": _file_sha256(feature_matrix),
        "selection_csv_sha256": _file_sha256(selection_csv),
        "encoder_config_frozen": asdict(encoder_config),
        "calibrator_config_frozen": asdict(calibrator_config),
        "seed": seed,
    }
    detail_path = output_dir / "packet_loss_development_predictions.csv"
    table_path = output_dir / "packet_loss_development_summary.csv"
    summary_path = output_dir / "packet_loss_development_summary.json"
    details.sort_values(
        ["domain", "label", "loss_mode", "loss_fraction"]
    ).to_csv(detail_path, index=False, lineterminator="\n")
    pd.DataFrame(summary_rows).sort_values(
        ["loss_fraction", "loss_mode"]
    ).to_csv(table_path, index=False, lineterminator="\n")
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "details": detail_path,
        "table": table_path,
        "summary": summary_path,
    }


def _load_feature_archive(
    feature_matrix: Path, selection_csv: Path
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    with np.load(feature_matrix, allow_pickle=False) as archive:
        labels_key = (
            "recording_labels"
            if "recording_labels" in archive.files
            else "labels"
        )
        recording_labels = archive[labels_key].astype(str)
        features = archive["features"].astype(np.float64)
        feature_names = archive["feature_names"].astype(str)
    manifest = (
        pd.read_csv(selection_csv)
        .set_index("label")
        .loc[recording_labels]
        .reset_index()
    )
    return features, feature_names, _with_domain(manifest)


def _stratified_accuracy_inference(
    frame: pd.DataFrame,
    permutations: int,
    seed: int,
) -> tuple[float, tuple[float, float]]:
    frame = frame.reset_index(drop=True)
    observed = float(frame["correct_evaluation_only"].mean())
    rng = np.random.default_rng(seed)
    grouped = [
        group.index.to_numpy()
        for _, group in frame.groupby("stratum", sort=True)
    ]
    truth = frame["activity_evaluation_only"].to_numpy(dtype=str)
    prediction = frame["predicted_activity"].to_numpy(dtype=str)
    null = np.empty(permutations, dtype=np.float64)
    for run in range(permutations):
        permuted = truth.copy()
        for indices in grouped:
            permuted[indices] = rng.permutation(permuted[indices])
        null[run] = float(np.mean(permuted == prediction))
    p_value = float((1 + np.sum(null >= observed)) / (permutations + 1))
    bootstrap = np.empty(permutations, dtype=np.float64)
    correctness = frame["correct_evaluation_only"].to_numpy(dtype=float)
    for run in range(permutations):
        selected = np.concatenate(
            [rng.choice(indices, size=len(indices), replace=True) for indices in grouped]
        )
        bootstrap[run] = float(np.mean(correctness[selected]))
    interval = (
        float(np.quantile(bootstrap, 0.025)),
        float(np.quantile(bootstrap, 0.975)),
    )
    return p_value, interval


def _confidence_curve(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for shots in (1, 3, 5):
        current = frame.loc[frame["shots"] == shots]
        overall = float(current["correct_evaluation_only"].mean())
        for coverage in (1.0, 0.75, 0.50, 0.25):
            indices: list[int] = []
            for _, group in current.groupby("stratum", sort=True):
                count = max(1, int(np.ceil(len(group) * coverage)))
                indices.extend(
                    group.sort_values(
                        ["confidence", "label"],
                        ascending=[False, True],
                    )
                    .head(count)
                    .index
                )
            selected = current.loc[indices]
            rows.append(
                {
                    "shots": shots,
                    "coverage": coverage,
                    "selected": int(len(selected)),
                    "accuracy": float(
                        selected["correct_evaluation_only"].mean()
                    ),
                    "accuracy_change": float(
                        selected["correct_evaluation_only"].mean() - overall
                    ),
                }
            )
    return pd.DataFrame(rows)


def _render_inductive_report(
    summary: dict[str, Any],
    shot_rows: Sequence[dict[str, Any]],
    band_rows: Sequence[dict[str, Any]],
    user_rows: Sequence[dict[str, Any]],
) -> str:
    lines = [
        "# Reconhecimento indutivo few-shot no WiMANS",
        "",
        "Este experimento transforma a representação não supervisionada em um "
        "reconhecedor de gravações isoladas. O encoder e os clusters foram "
        "ajustados somente nas 378 gravações de desenvolvimento com três usuários. "
        "Os nomes das atividades entram apenas na pequena camada de calibração.",
        "",
        "## Fronteira experimental",
        "",
        "- o encoder não recebe rótulos;",
        "- cada gravação de avaliação é transformada sem refit e sem observar o lote;",
        "- encoder, calibrador e escopo foram escolhidos somente no desenvolvimento;",
        "- as 972 gravações já haviam sido inspecionadas em trabalho anterior; "
        "portanto este resultado é pós-hoc, não um novo teste confirmatório;",
        "- nenhum melhor sorteio de calibração foi escolhido na avaliação.",
        "",
        "## Resultado da execução primária",
        "",
        "| Exemplos por atividade e domínio | Acurácia | IC bootstrap 95% | p | Cobertura por rejeição | Acurácia aceita |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in shot_rows:
        lines.append(
            f"| {row['shots']} | {row['accuracy']:.3f} | "
            f"[{row['bootstrap_ci_low']:.3f}, {row['bootstrap_ci_high']:.3f}] | "
            f"{row['stratified_permutation_p_value']:.4f} | "
            f"{row['rejection_coverage']:.3f} | {row['accepted_accuracy']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Resultado por banda (cinco exemplos por atividade)",
            "",
            "| Banda | Gravações | Acurácia | Cobertura por rejeição |",
            "|---:|---:|---:|---:|",
        ]
    )
    for row in band_rows:
        lines.append(
            f"| {row['wifi_band']:.1f} GHz | {row['recordings']} | "
            f"{row['accuracy']:.3f} | {row['rejection_coverage']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Resultado por quantidade de usuários (cinco exemplos)",
            "",
            "| Usuários | Gravações | Acurácia | Cobertura por rejeição |",
            "|---:|---:|---:|---:|",
        ]
    )
    for row in user_rows:
        lines.append(
            f"| {row['number_of_users']} | {row['recordings']} | "
            f"{row['accuracy']:.3f} | {row['rejection_coverage']:.3f} |"
        )
    open_set = summary["development_open_set_validation"]
    lines.extend(
        [
            "",
            "## Atividade desconhecida no desenvolvimento",
            "",
            "No protocolo leave-one-activity-out, uma atividade inteira é removida "
            "do ajuste e um grupo de participantes também fica fora do treino.",
            "",
            "| Sensibilidade ao desconhecido | Retenção de conhecidos | Acurácia balanceada |",
            "|---:|---:|---:|",
            f"| {open_set['unknown_activity_recall']:.3f} | "
            f"{open_set['known_activity_recall']:.3f} | "
            f"{open_set['balanced_open_set_accuracy']:.3f} |",
            "",
            "A rejeição por distância é apenas moderada; ela deve ser tratada como "
            "alerta de incerteza, não como detector confiável de atividade nova.",
            "",
            "## Robustez a perda simulada de pacotes no desenvolvimento",
            "",
            "| Perda | Modo | Acurácia | Concordância com sinal limpo | Confiança média |",
            "|---:|---|---:|---:|---:|",
        ]
    )
    for row in summary["development_packet_loss_validation"]:
        lines.append(
            f"| {100 * row['loss_fraction']:.0f}% | {row['loss_mode']} | "
            f"{row['activity_accuracy']:.3f} | "
            f"{row['prediction_agreement_with_clean']:.3f} | "
            f"{row['mean_confidence']:.3f} |"
        )
    lines.extend(
        [
            "",
            (
                "Os arrays de amplitude do WiMANS não incluem timestamps de pacotes "
                "nem uma máscara real de perdas. Por isso, perdas aleatórias e em "
                "rajada foram simuladas; isto é um teste de estresse, não uma "
                "estimativa da perda real da coleta."
                if summary["development_packet_loss_validation"]
                else "Não aplicável nesta execução sobre características multimodais "
                "pré-computadas; o teste anterior permanece válido apenas para amplitude."
            ),
            "",
            "## Interpretação",
            "",
            "Este é um problema mais difícil que o agrupamento transdutivo anterior: "
            "o modelo não reconstrói o mapa usando as gravações de teste e não usa "
            "seus rótulos para ajustar encoder ou clusters. O resultado mede a "
            "capacidade de reconhecer uma nova gravação após calibração mínima.",
            "",
            "A saída com nome é few-shot, não totalmente não supervisionada. A "
            "contribuição sem rótulos permanece no aprendizado da representação, "
            "na formação dos clusters e na confiança. A tese pode afirmar "
            "reconhecimento de atividade coletiva acima do acaso, mas não separação "
            "direta de cada pessoa em cenas simultâneas heterogêneas.",
            "",
        ]
    )
    return "\n".join(lines)


def _plot_inductive_results(
    path: Path,
    shot_frame: pd.DataFrame,
    band_frame: pd.DataFrame,
    user_frame: pd.DataFrame,
    curve: pd.DataFrame,
) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes[0, 0].plot(
        shot_frame["shots"],
        100 * shot_frame["accuracy"],
        marker="o",
        color="#1f5a94",
    )
    axes[0, 0].fill_between(
        shot_frame["shots"],
        100 * shot_frame["bootstrap_ci_low"],
        100 * shot_frame["bootstrap_ci_high"],
        color="#1f5a94",
        alpha=0.15,
    )
    axes[0, 0].axhline(100 / 9, color="0.35", linestyle="--")
    axes[0, 0].set_title("Inductive few-shot recognition")
    axes[0, 0].set_xlabel("calibration examples per activity/domain")
    axes[0, 0].set_ylabel("post-hoc recovery (%)")
    axes[0, 0].set_xticks([1, 3, 5])

    axes[0, 1].bar(
        [str(value) for value in band_frame["wifi_band"]],
        100 * band_frame["accuracy"],
        color=["#f2994a", "#2f80ed"],
    )
    axes[0, 1].set_title("Five-shot recovery by Wi-Fi band")
    axes[0, 1].set_xlabel("GHz")
    axes[0, 1].set_ylabel("recovery (%)")

    axes[1, 0].bar(
        [str(value) for value in user_frame["number_of_users"]],
        100 * user_frame["accuracy"],
        color="#27ae60",
    )
    axes[1, 0].set_title("Five-shot recovery by simultaneous users")
    axes[1, 0].set_xlabel("users")
    axes[1, 0].set_ylabel("recovery (%)")

    for shots, current in curve.groupby("shots", sort=True):
        ordered = current.sort_values("coverage")
        axes[1, 1].plot(
            100 * ordered["coverage"],
            100 * ordered["accuracy"],
            marker="o",
            label=f"{shots}-shot",
        )
    axes[1, 1].set_title("Label-free confidence selection")
    axes[1, 1].set_xlabel("retained coverage (%)")
    axes[1, 1].set_ylabel("recovery (%)")
    axes[1, 1].set_xticks([25, 50, 75, 100])
    axes[1, 1].legend()
    for axis in axes.flat:
        axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run_inductive_recognition(
    development_feature_matrix: Path,
    development_selection_csv: Path,
    evaluation_feature_matrix: Path,
    evaluation_selection_csv: Path,
    encoder_search_manifest: Path,
    calibrator_search_manifest: Path,
    output_dir: Path,
    calibration_runs: int = 20,
    permutations: int = 1999,
    seed: int = BENCHMARK_SEED,
    recognition_scope_manifest: Path | None = None,
    run_packet_loss_validation: bool = True,
) -> dict[str, Path]:
    """Fit on development, then evaluate fixed single-recording recognition post-hoc."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    development, feature_names, development_manifest = _load_feature_archive(
        development_feature_matrix, development_selection_csv
    )
    evaluation, evaluation_names, evaluation_manifest = _load_feature_archive(
        evaluation_feature_matrix, evaluation_selection_csv
    )
    if not np.array_equal(feature_names, evaluation_names):
        raise ValueError("development and evaluation feature names differ")
    encoder_payload = json.loads(
        encoder_search_manifest.read_text(encoding="utf-8")
    )
    calibrator_payload = json.loads(
        calibrator_search_manifest.read_text(encoding="utf-8")
    )
    if recognition_scope_manifest is None:
        recognition_scope_manifest = (
            calibrator_search_manifest.parent / "scope_manifest.json"
        )
    scope_payload = json.loads(
        recognition_scope_manifest.read_text(encoding="utf-8")
    )
    encoder_config = EncoderConfig(**encoder_payload["chosen_config"])
    calibrator_config = CalibratorConfig(
        **calibrator_payload["chosen_calibrator"]
    )
    if encoder_payload.get("previous_972_recording_holdout_accessed") is not False:
        raise ValueError("encoder search manifest does not prove holdout isolation")
    if calibrator_payload.get("previous_972_recording_holdout_accessed") is not False:
        raise ValueError("calibrator search manifest does not prove holdout isolation")
    if scope_payload.get("previous_972_recording_holdout_accessed") is not False:
        raise ValueError("scope search manifest does not prove holdout isolation")
    if scope_payload.get("chosen_scope") != "per_domain":
        raise ValueError(
            "this runner implements the development-selected per_domain scope"
        )
    development_validation_dir = output_dir / "development_validation"
    open_set_outputs = evaluate_open_set_development(
        development_feature_matrix,
        development_selection_csv,
        development_validation_dir,
        encoder_config,
        seed,
    )
    if run_packet_loss_validation:
        packet_loss_outputs = evaluate_packet_loss_development(
            development_feature_matrix,
            development_selection_csv,
            development_validation_dir,
            encoder_config,
            calibrator_config,
            seed,
        )
    else:
        packet_loss_path = (
            development_validation_dir
            / "packet_loss_development_summary.json"
        )
        packet_loss_path.parent.mkdir(parents=True, exist_ok=True)
        packet_loss_path.write_text(
            json.dumps(
                {
                    "status": "not_applicable_to_precomputed_multimodal_features",
                    "loss_settings": [],
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        packet_loss_outputs = {"summary": packet_loss_path}
    open_set_summary = json.loads(
        open_set_outputs["summary"].read_text(encoding="utf-8")
    )
    packet_loss_summary = json.loads(
        packet_loss_outputs["summary"].read_text(encoding="utf-8")
    )

    sensitivity_rows: list[dict[str, Any]] = []
    for domain_index, domain in enumerate(
        sorted(development_manifest["domain"].unique())
    ):
        development_mask = (
            development_manifest["domain"].to_numpy(dtype=str) == domain
        )
        evaluation_mask = (
            evaluation_manifest["domain"].to_numpy(dtype=str) == domain
        )
        if not np.any(evaluation_mask):
            raise ValueError(f"evaluation has no recordings for domain {domain}")
        train_features = development[development_mask]
        train_labels = development_manifest.loc[
            development_mask, "activity"
        ].to_numpy(dtype=str)
        target_features = evaluation[evaluation_mask]
        target_manifest = evaluation_manifest.loc[evaluation_mask]
        model = fit_unlabeled_domain_model(
            train_features,
            feature_names,
            encoder_config,
            clusters=len(ACTIVITY_ORDER),
            seed=seed + domain_index,
        )
        safe_domain = domain.replace(".", "_")
        model_path = model_dir / f"{safe_domain}_unlabeled.npz"
        model.save(model_path)
        unlabeled = model.predict_unlabeled(target_features)
        for shots in (1, 3, 5):
            for calibration_run in range(calibration_runs):
                calibration_seed = (
                    seed + 10_000 * domain_index + 100 * calibration_run + shots
                )
                recognizer = fit_few_shot_recognizer(
                    model.encoder,
                    train_features,
                    train_labels,
                    shots,
                    calibrator_config,
                    calibration_seed,
                )
                named = recognizer.predict(target_features)
                if calibration_run == 0:
                    recognizer.save(
                        model_dir
                        / f"{safe_domain}_{shots}shot_recognizer.npz",
                        f"{safe_domain}_unlabeled_encoder.npz",
                    )
                confidence = np.clip(
                    0.5 * unlabeled["confidence"]
                    + 0.5 * named["recognizer_margin"],
                    0.0,
                    1.0,
                )
                for local_index, (_, metadata) in enumerate(
                    target_manifest.iterrows()
                ):
                    sensitivity_rows.append(
                        {
                            "label": metadata["label"],
                            "domain": domain,
                            "wifi_band": float(metadata["wifi_band"]),
                            "number_of_users": int(metadata["number_of_users"]),
                            "group": int(metadata["group"]),
                            "stratum": (
                                f"users{int(metadata['number_of_users'])}_{domain}"
                            ),
                            "activity_evaluation_only": metadata["activity"],
                            "shots": shots,
                            "calibration_run": calibration_run,
                            "cluster": int(unlabeled["cluster"][local_index]),
                            "predicted_activity": named["activity"][local_index],
                            "correct_evaluation_only": bool(
                                named["activity"][local_index]
                                == metadata["activity"]
                            ),
                            "confidence": float(confidence[local_index]),
                            "unlabeled_confidence": float(
                                unlabeled["confidence"][local_index]
                            ),
                            "recognizer_margin": float(
                                named["recognizer_margin"][local_index]
                            ),
                            "distance": float(unlabeled["distance"][local_index]),
                            "accepted": bool(unlabeled["accepted"][local_index]),
                        }
                    )
    sensitivity = pd.DataFrame(sensitivity_rows)
    primary = sensitivity.loc[sensitivity["calibration_run"] == 0].copy()
    primary["correct_evaluation_only"] = primary[
        "correct_evaluation_only"
    ].astype(bool)

    shot_rows: list[dict[str, Any]] = []
    for shots in (1, 3, 5):
        current = primary.loc[primary["shots"] == shots]
        accepted = current["accepted"].to_numpy(dtype=bool)
        p_value, interval = _stratified_accuracy_inference(
            current, permutations, seed + shots
        )
        shot_rows.append(
            {
                "shots": shots,
                "recordings": int(len(current)),
                "accuracy": float(current["correct_evaluation_only"].mean()),
                "bootstrap_ci_low": interval[0],
                "bootstrap_ci_high": interval[1],
                "stratified_permutation_p_value": p_value,
                "rejection_coverage": float(np.mean(accepted)),
                "accepted_accuracy": float(
                    current.loc[accepted, "correct_evaluation_only"].mean()
                )
                if np.any(accepted)
                else 0.0,
            }
        )
    five = primary.loc[primary["shots"] == 5]
    band_rows = [
        {
            "wifi_band": float(band),
            "recordings": int(len(group)),
            "accuracy": float(group["correct_evaluation_only"].mean()),
            "rejection_coverage": float(group["accepted"].mean()),
        }
        for band, group in five.groupby("wifi_band", sort=True)
    ]
    user_rows = [
        {
            "number_of_users": int(users),
            "recordings": int(len(group)),
            "accuracy": float(group["correct_evaluation_only"].mean()),
            "rejection_coverage": float(group["accepted"].mean()),
        }
        for users, group in five.groupby("number_of_users", sort=True)
    ]
    activity_rows = [
        {
            "activity": activity,
            "recordings": int(len(group)),
            "accuracy": float(group["correct_evaluation_only"].mean()),
        }
        for activity, group in five.groupby(
            "activity_evaluation_only", sort=True
        )
    ]
    stratum_rows = [
        {
            "stratum": stratum,
            "recordings": int(len(group)),
            "accuracy": float(group["correct_evaluation_only"].mean()),
            "raw_cluster_ari": float(
                adjusted_rand_score(
                    group["activity_evaluation_only"], group["cluster"]
                )
            ),
            "rejection_coverage": float(group["accepted"].mean()),
        }
        for stratum, group in five.groupby("stratum", sort=True)
    ]
    calibration_rows = [
        {
            "shots": int(shots),
            "calibration_run": int(run),
            "accuracy": float(group["correct_evaluation_only"].mean()),
        }
        for (shots, run), group in sensitivity.groupby(
            ["shots", "calibration_run"], sort=True
        )
    ]
    curve = _confidence_curve(primary)
    shot_frame = pd.DataFrame(shot_rows)
    band_frame = pd.DataFrame(band_rows)
    user_frame = pd.DataFrame(user_rows)
    calibration_frame = pd.DataFrame(calibration_rows)
    five_sensitivity = calibration_frame.loc[
        calibration_frame["shots"] == 5, "accuracy"
    ].to_numpy(dtype=float)
    summary = {
        "study": "post-hoc inductive few-shot recognition on prior holdout",
        "evaluation_status": "post_hoc_already_inspected_not_confirmatory",
        "development_recordings": int(len(development)),
        "evaluation_recordings": int(len(evaluation)),
        "encoder_config": asdict(encoder_config),
        "calibrator_config": asdict(calibrator_config),
        "deployment_scope": scope_payload["chosen_scope"],
        "labels_used_for_encoder_or_clustering": False,
        "labels_used_for_few_shot_activity_naming": True,
        "target_batch_refit": False,
        "target_labels_used_for_model_selection": False,
        "primary_calibration_run": 0,
        "calibration_runs_reported_without_best_run_selection": calibration_runs,
        "primary_results": shot_rows,
        "five_shot_calibration_sensitivity": {
            "minimum": float(np.min(five_sensitivity)),
            "median": float(np.median(five_sensitivity)),
            "maximum": float(np.max(five_sensitivity)),
        },
        "development_open_set_validation": {
            "unknown_activity_recall": open_set_summary[
                "unknown_activity_recall"
            ],
            "known_activity_recall": open_set_summary[
                "known_activity_recall"
            ],
            "balanced_open_set_accuracy": open_set_summary[
                "balanced_open_set_accuracy"
            ],
        },
        "development_packet_loss_validation": packet_loss_summary[
            "loss_settings"
        ],
        "development_packet_loss_validation_status": packet_loss_summary.get(
            "status", "completed"
        ),
    }

    primary.to_csv(
        output_dir / "primary_recording_predictions.csv",
        index=False,
        lineterminator="\n",
    )
    sensitivity.to_csv(
        output_dir / "calibration_sensitivity_predictions.csv",
        index=False,
        lineterminator="\n",
    )
    shot_frame.to_csv(
        output_dir / "shot_summary.csv", index=False, lineterminator="\n"
    )
    band_frame.to_csv(
        output_dir / "band_summary.csv", index=False, lineterminator="\n"
    )
    user_frame.to_csv(
        output_dir / "user_count_summary.csv", index=False, lineterminator="\n"
    )
    pd.DataFrame(activity_rows).to_csv(
        output_dir / "activity_summary.csv", index=False, lineterminator="\n"
    )
    pd.DataFrame(stratum_rows).to_csv(
        output_dir / "stratum_summary.csv", index=False, lineterminator="\n"
    )
    calibration_frame.to_csv(
        output_dir / "calibration_run_summary.csv",
        index=False,
        lineterminator="\n",
    )
    curve.to_csv(
        output_dir / "confidence_curve.csv", index=False, lineterminator="\n"
    )
    summary_path = output_dir / "inductive_recognition_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report_path = output_dir / "inductive_recognition_report.md"
    report_path.write_text(
        _render_inductive_report(summary, shot_rows, band_rows, user_rows),
        encoding="utf-8",
        newline="\n",
    )
    plot_path = output_dir / "inductive_recognition_results.png"
    _plot_inductive_results(
        plot_path, shot_frame, band_frame, user_frame, curve
    )
    artifact_paths = sorted(
        [
            path
            for path in output_dir.rglob("*")
            if path.is_file()
            and path.name != "inductive_recognition_manifest.json"
        ],
        key=lambda path: path.relative_to(output_dir).as_posix(),
    )
    artifact_hashes = {
        path.relative_to(output_dir).as_posix(): _file_sha256(path)
        for path in artifact_paths
    }
    manifest_path = output_dir / "inductive_recognition_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "seed": seed,
                "permutations": permutations,
                "calibration_runs": calibration_runs,
                "development_feature_matrix_sha256": _file_sha256(
                    development_feature_matrix
                ),
                "development_selection_sha256": _file_sha256(
                    development_selection_csv
                ),
                "evaluation_feature_matrix_sha256": _file_sha256(
                    evaluation_feature_matrix
                ),
                "evaluation_selection_sha256": _file_sha256(
                    evaluation_selection_csv
                ),
                "encoder_search_manifest_sha256": _file_sha256(
                    encoder_search_manifest
                ),
                "calibrator_search_manifest_sha256": _file_sha256(
                    calibrator_search_manifest
                ),
                "recognition_scope_manifest_sha256": _file_sha256(
                    recognition_scope_manifest
                ),
                "inductive_recognition_source_sha256": _file_sha256(
                    Path(__file__)
                ),
                "encoder_config": asdict(encoder_config),
                "calibrator_config": asdict(calibrator_config),
                "deployment_scope": scope_payload["chosen_scope"],
                "fit_api_parameters": list(
                    inspect.signature(fit_unlabeled_domain_model).parameters
                ),
                "labels_used_for_encoder_or_clustering": False,
                "target_batch_refit": False,
                "packet_loss_validation_run": run_packet_loss_validation,
                "evaluation_status": (
                    "post_hoc_already_inspected_not_confirmatory"
                ),
                "artifacts_sha256": artifact_hashes,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "summary": summary_path,
        "report": report_path,
        "plot": plot_path,
        "predictions": output_dir / "primary_recording_predictions.csv",
        "manifest": manifest_path,
        "models": model_dir,
        "open_set_summary": open_set_outputs["summary"],
        "packet_loss_summary": packet_loss_outputs["summary"],
    }
