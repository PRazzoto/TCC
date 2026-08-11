from __future__ import annotations

import inspect

import numpy as np

from wimans_pipeline.inductive_recognition import (
    EncoderConfig,
    CalibratorConfig,
    FittedActivityRecognizer,
    FittedInductiveEncoder,
    UnlabeledDomainModel,
    assess_csi_quality,
    apply_calibrated_model,
    apply_prototype_recognizer,
    calibrate_activity_prototypes,
    calibrate_cluster_names,
    fit_inductive_encoder,
    fit_few_shot_recognizer,
    fit_unlabeled_domain_model,
    simulate_packet_loss,
)
from wimans_pipeline.unsupervised_benchmark import ACTIVITY_ORDER


def _separated_features() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    centers = np.eye(9, dtype=float) * 8.0
    features = np.vstack(
        [center + rng.normal(0.0, 0.05, size=(6, 9)) for center in centers]
    )
    labels = np.repeat(np.asarray(ACTIVITY_ORDER), 6)
    return features, labels


def test_unlabeled_fit_apis_have_no_label_parameters() -> None:
    for function in (fit_inductive_encoder, fit_unlabeled_domain_model):
        parameters = inspect.signature(function).parameters
        assert "labels" not in parameters
        assert "activities" not in parameters


def test_single_recording_transform_does_not_depend_on_target_batch() -> None:
    features, _ = _separated_features()
    names = [f"stat_feature_{index}" for index in range(features.shape[1])]
    config = EncoderConfig("test", "motion", "pca", 4)
    encoder = fit_inductive_encoder(features, names, config)
    single = encoder.transform(features[[3]])[0]
    batch = encoder.transform(features[[1, 3, 7]])[1]
    assert np.allclose(single, batch)


def test_encoder_and_domain_model_round_trip_without_pickle(tmp_path) -> None:
    features, _ = _separated_features()
    names = [f"stat_feature_{index}" for index in range(features.shape[1])]
    config = EncoderConfig(
        "denoise_test",
        "motion",
        "denoising",
        5,
        corruption=0.2,
        noise=0.01,
    )
    model = fit_unlabeled_domain_model(features, names, config)
    path = tmp_path / "domain_model.npz"
    model.save(path)
    restored = UnlabeledDomainModel.load(path)
    expected = model.predict_unlabeled(features)
    actual = restored.predict_unlabeled(features)
    assert np.array_equal(expected["cluster"], actual["cluster"])
    assert np.allclose(expected["confidence"], actual["confidence"])
    encoder_path = tmp_path / "standalone_encoder.npz"
    model.encoder.save(encoder_path)
    loaded_encoder = FittedInductiveEncoder.load(encoder_path)
    assert np.allclose(
        model.encoder.transform(features),
        loaded_encoder.transform(features),
    )


def test_few_shot_calibration_names_anonymous_clusters() -> None:
    features, labels = _separated_features()
    names = [f"stat_feature_{index}" for index in range(features.shape[1])]
    config = EncoderConfig("test", "motion", "pca", 8)
    model = fit_unlabeled_domain_model(features, names, config)
    mapping = calibrate_cluster_names(model, features, labels, shots=1)
    prediction = apply_calibrated_model(model, mapping, features)
    assert np.mean(prediction["activity"] == labels) == 1.0
    assert prediction["confidence"].shape == (len(features),)
    assert prediction["accepted"].dtype == np.bool_
    prototypes = calibrate_activity_prototypes(
        model.encoder, features, labels, shots=1
    )
    prototype_prediction = apply_prototype_recognizer(
        model, prototypes, features
    )
    assert np.mean(prototype_prediction["activity"] == labels) == 1.0


def test_regularized_few_shot_recognizer_round_trip(tmp_path) -> None:
    features, labels = _separated_features()
    names = [f"stat_feature_{index}" for index in range(features.shape[1])]
    encoder = fit_inductive_encoder(
        features, names, EncoderConfig("test", "motion", "pca", 8)
    )
    recognizer = fit_few_shot_recognizer(
        encoder,
        features,
        labels,
        shots=3,
        config=CalibratorConfig("ridge", "ridge", 1.0),
    )
    encoder_path = tmp_path / "encoder.npz"
    recognizer_path = tmp_path / "recognizer.npz"
    encoder.save(encoder_path)
    recognizer.save(recognizer_path, encoder_path.name)
    restored = FittedActivityRecognizer.load(recognizer_path)
    assert np.array_equal(
        recognizer.predict(features)["activity"],
        restored.predict(features)["activity"],
    )
    nearest = fit_few_shot_recognizer(
        encoder,
        features,
        labels,
        shots=3,
        config=CalibratorConfig("nearest_1", "nearest", 1.0),
    )
    nearest_path = tmp_path / "nearest_recognizer.npz"
    nearest.save(nearest_path, encoder_path.name)
    restored_nearest = FittedActivityRecognizer.load(nearest_path)
    assert np.array_equal(
        nearest.predict(features)["activity"],
        restored_nearest.predict(features)["activity"],
    )


def test_packet_loss_masks_are_exact_deterministic_and_non_destructive() -> None:
    amplitudes = np.ones((100, 3, 3, 30), dtype=float)
    random_a, random_mask_a = simulate_packet_loss(
        amplitudes, 0.25, "random", seed=17
    )
    random_b, random_mask_b = simulate_packet_loss(
        amplitudes, 0.25, "random", seed=17
    )
    contiguous, contiguous_mask = simulate_packet_loss(
        amplitudes, 0.10, "contiguous", seed=19
    )
    assert random_mask_a.sum() == 25
    assert np.array_equal(random_mask_a, random_mask_b)
    assert np.array_equal(np.isnan(random_a), np.isnan(random_b))
    assert contiguous_mask.sum() == 10
    indices = np.flatnonzero(contiguous_mask)
    assert np.all(np.diff(indices) == 1)
    assert np.isfinite(amplitudes).all()
    quality = assess_csi_quality(random_a)
    assert quality["packet_rows"] == 100
    assert quality["affected_packet_row_fraction"] == 0.25
