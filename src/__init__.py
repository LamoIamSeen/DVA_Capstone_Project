# -*- coding: UTF-8 -*-
"""
src — PRNU project modules for video analysis and forensic verification
========================================================================
"""
from src.video_processor import VideoProcessor, VideoProcessorError
from src.fingerprint_builder import FingerprintBuilder, FingerprintError
from src.video_analyzer import (
    VideoAnalyzer,
    VideoAnalyzerError,
    consolidate_multi_group_analysis,
    CONF_NO_MATCH,
    CONF_INCONCLUSIVE,
    CONF_PROBABLE,
    CONF_STRONG,
)
from src.evaluator import Evaluator, EvaluatorError
from src.validator import ForensicValidator

__all__ = [
    "VideoProcessor", "VideoProcessorError",
    "FingerprintBuilder", "FingerprintError",
    "VideoAnalyzer", "VideoAnalyzerError",
    "consolidate_multi_group_analysis",
    "CONF_NO_MATCH", "CONF_INCONCLUSIVE", "CONF_PROBABLE", "CONF_STRONG",
    "Evaluator", "EvaluatorError",
    "ForensicValidator",
]
