"""Reusable WiMANS CSI activity-analysis pipeline."""

from .features import extract_window_features
from .filtering import lowpass_filter
from .io import AnnotationRecord, find_mat_path, get_annotation, load_csi_amplitudes
from .separation import separate_sources
from .enhanced_pilot import separate_iva_views
from .movement_enhancement import (
    extract_video_motion_reference,
    run_movement_enhancement,
    separate_ntf_views,
)
from .evaluation_integrity import (
    evaluate_reference_integrity,
    extract_corrected_motion_reference,
    extract_frame_pts,
    interpolate_roi_keyframes,
    load_roi_keyframes,
    run_evaluation_integrity,
    score_timing_sensitivity,
)
from .guided_separation import (
    GuidedPLSConfig,
    guided_pls_predictions,
    purged_interleaved_folds,
    retrained_circular_shift_test,
    run_guided_separation,
)
from .unsupervised_benchmark import (
    BenchmarkMethod,
    cluster_unlabeled,
    extract_motion_signature,
    run_unsupervised_benchmark,
)
from .unsupervised_holdout import (
    fixed_unlabeled_activity_clusters,
    run_generalization_holdout,
)
from .unsupervised_refinement import (
    FROZEN_CONSENSUS_MEMBERS,
    PERFORMANCE_CONSENSUS_MEMBERS,
    ConsensusMember,
    coassociation_matrix,
    consensus_from_partitions,
    fixed_consensus_activity_clusters,
    run_consensus_refinement,
)
from .unsupervised_confidence import (
    align_partition,
    fixed_activity_clusters_with_confidence,
    run_confidence_audit,
)
from .inductive_recognition import (
    CalibratorConfig,
    EncoderConfig,
    FittedActivityRecognizer,
    FittedInductiveEncoder,
    UnlabeledDomainModel,
    assess_csi_quality,
    evaluate_open_set_development,
    evaluate_packet_loss_development,
    fit_few_shot_recognizer,
    fit_inductive_encoder,
    fit_unlabeled_domain_model,
    predict_inductive_recording,
    run_inductive_recognition,
    search_few_shot_calibrators,
    search_inductive_recognition,
    search_recognition_scope,
    simulate_packet_loss,
)
from .phase_recognition import (
    build_phase_fusion_feature_matrix,
    extract_phase_motion_signatures,
    load_complex_csi,
    phase_candidate_configs,
    phase_motion_tensors,
    search_phase_recognition,
)

__all__ = [
    "AnnotationRecord",
    "extract_window_features",
    "find_mat_path",
    "get_annotation",
    "load_csi_amplitudes",
    "lowpass_filter",
    "separate_sources",
    "separate_iva_views",
    "extract_video_motion_reference",
    "run_movement_enhancement",
    "separate_ntf_views",
    "evaluate_reference_integrity",
    "extract_corrected_motion_reference",
    "extract_frame_pts",
    "interpolate_roi_keyframes",
    "load_roi_keyframes",
    "run_evaluation_integrity",
    "score_timing_sensitivity",
    "GuidedPLSConfig",
    "guided_pls_predictions",
    "purged_interleaved_folds",
    "retrained_circular_shift_test",
    "run_guided_separation",
    "BenchmarkMethod",
    "cluster_unlabeled",
    "extract_motion_signature",
    "run_unsupervised_benchmark",
    "fixed_unlabeled_activity_clusters",
    "run_generalization_holdout",
    "ConsensusMember",
    "FROZEN_CONSENSUS_MEMBERS",
    "PERFORMANCE_CONSENSUS_MEMBERS",
    "coassociation_matrix",
    "consensus_from_partitions",
    "fixed_consensus_activity_clusters",
    "run_consensus_refinement",
    "align_partition",
    "fixed_activity_clusters_with_confidence",
    "run_confidence_audit",
    "CalibratorConfig",
    "EncoderConfig",
    "FittedActivityRecognizer",
    "FittedInductiveEncoder",
    "UnlabeledDomainModel",
    "assess_csi_quality",
    "evaluate_open_set_development",
    "evaluate_packet_loss_development",
    "fit_few_shot_recognizer",
    "fit_inductive_encoder",
    "fit_unlabeled_domain_model",
    "predict_inductive_recording",
    "run_inductive_recognition",
    "search_few_shot_calibrators",
    "search_inductive_recognition",
    "search_recognition_scope",
    "simulate_packet_loss",
    "build_phase_fusion_feature_matrix",
    "extract_phase_motion_signatures",
    "load_complex_csi",
    "phase_candidate_configs",
    "phase_motion_tensors",
    "search_phase_recognition",
]
