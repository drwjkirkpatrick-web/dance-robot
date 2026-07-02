# dance_robot.learning — Dance learning pipeline
#
# This package handles the full learning pipeline for the dance robot:
#   1. dance_learner.py  — YouTube → pose extraction → move mapping (Hermes-powered)
#   2. iteration_engine.py — Expected vs actual comparison and refinement
#   3. voice_learner.py  — Voice command fine-tuning protocol
#
# Architecture:
#   YouTube/Video → DanceLearner → PoseExtractor → MoveMapper → DanceRoutine
#                                                                    │
#   DanceRoutine → IterationEngine → DeltaAnalysis → RefinementPlan → RefinedRoutine
#                                                                    │
#   VoiceCommands → VoiceLearner → FineTunedWhisper → Better STT
#
# All modules use mock-safe imports: try/except ImportError with mock_mode flag.
# Heavy inline comments with LEARNING NOTE: and WHY: annotations.
#
# Reference: Weaver at /home/walker/projects/weaver/weaver/ for patterns.

from __future__ import annotations

# ─── Mock-safe imports ───────────────────────────────────────────────────
# LEARNING NOTE: On the Raspberry Pi 5, some dependencies (yt-dlp, MediaPipe,
# faster-whisper) are heavy. We use try/except to gracefully degrade to mock
# mode when they're not available. This lets us develop and test on any machine.

try:
    from dance_robot.learning.dance_learner import DanceLearner, DanceLearnerConfig
    _HAS_DANCE_LEARNER = True
except ImportError:
    _HAS_DANCE_LEARNER = False

try:
    from dance_robot.learning.iteration_engine import IterationEngine, IterationConfig
    _HAS_ITERATION_ENGINE = True
except ImportError:
    _HAS_ITERATION_ENGINE = False

try:
    from dance_robot.learning.voice_learner import VoiceLearner, VoiceLearnerConfig
    _HAS_VOICE_LEARNER = True
except ImportError:
    _HAS_VOICE_LEARNER = False

__all__ = [
    "DanceLearner",
    "DanceLearnerConfig",
    "IterationEngine",
    "IterationConfig",
    "VoiceLearner",
    "VoiceLearnerConfig",
]
