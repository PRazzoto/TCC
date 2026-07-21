"""Reusable WiMANS CSI activity-analysis pipeline."""

from .features import extract_window_features
from .filtering import lowpass_filter
from .io import AnnotationRecord, find_mat_path, get_annotation, load_csi_amplitudes
from .separation import separate_sources

__all__ = [
    "AnnotationRecord",
    "extract_window_features",
    "find_mat_path",
    "get_annotation",
    "load_csi_amplitudes",
    "lowpass_filter",
    "separate_sources",
]
