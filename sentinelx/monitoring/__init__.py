"""Module D: behavioural, activation-based and ensemble runtime safety monitors."""

from sentinelx.monitoring.calibration import CalibratedDetector
from sentinelx.monitoring.classifiers import DETECTORS, Detector, make_detector
from sentinelx.monitoring.ensemble import MultiViewEnsemble
from sentinelx.monitoring.features import BehavioralFeatureExtractor, TrajectoryFeatureExtractor
from sentinelx.monitoring.thresholds import optimize_threshold

__all__ = [
    "DETECTORS",
    "BehavioralFeatureExtractor",
    "CalibratedDetector",
    "Detector",
    "MultiViewEnsemble",
    "TrajectoryFeatureExtractor",
    "make_detector",
    "optimize_threshold",
]
