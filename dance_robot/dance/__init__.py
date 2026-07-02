# dance_robot/dance/__init__.py — Dance Core package for dance-robot
#
# This package contains the core dance modules for the 18DOF hexapod
# dance robot. It provides:
#
#   - beat_detector: Always-on FFT beat detection with genre classification
#   - dance_engine:  Routine execution engine with beat-synced transitions
#   - move_library:  27+ pre-built moves including African dance primitives
#   - dance_db:      SQLite dance database with versioning and curation
#   - dance_safety:  Dance-specific safety checks and governor
#
# Architecture:
#
#   BeatDetector ──BEAT_DETECTED──→ DanceEngine ──moves──→ DanceSafetyGovernor
#                                                              │
#                                                              ▼ safe angles
#                                                          ServoDriver
#
#   DanceDB ←── DanceEngine (records routines, iterations)
#   MoveLibrary ←── DanceEngine (looks up moves by name)
#
# All modules use mock-safe imports (try/except ImportError) so the
# package can be imported and tested on any machine without hardware.
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

# ─── Public API ────────────────────────────────────────────────────────────
# Expose the key classes and data structures at the package level so
# consumers can do `from dance_robot.dance import BeatDetector, DanceEngine, ...`

from dance_robot.dance.beat_detector import (
    Beat,
    BeatDetector,
    BeatDetectorConfig,
    AlwaysOnBeatDetector,
    Genre,
    get_beat_detector,
)

from dance_robot.dance.dance_engine import (
    DanceMove,
    DanceRoutine,
    DanceEngine,
    TransitionType,
    get_dance_engine,
)

from dance_robot.dance.move_library import (
    ALL_MOVES,
    MOVE_CATEGORIES,
    get_move,
    list_moves,
    list_moves_by_category,
    list_moves_by_genre,
    create_routine,
)

from dance_robot.dance.dance_db import (
    DanceDB,
    DanceRecord,
    DanceVersion,
    IterationRecord,
    CurationAction,
    DanceStatus,
    get_dance_db,
)

from dance_robot.dance.dance_safety import (
    DanceSafetyGovernor,
    DanceSafetyLevel,
    DanceThresholds,
    DanceSessionState,
    get_dance_safety_governor,
)

__all__ = [
    # Beat detection
    "Beat",
    "BeatDetector",
    "BeatDetectorConfig",
    "AlwaysOnBeatDetector",
    "Genre",
    "get_beat_detector",
    # Dance engine
    "DanceMove",
    "DanceRoutine",
    "DanceEngine",
    "TransitionType",
    "get_dance_engine",
    # Move library
    "ALL_MOVES",
    "MOVE_CATEGORIES",
    "get_move",
    "list_moves",
    "list_moves_by_category",
    "list_moves_by_genre",
    "create_routine",
    # Dance DB
    "DanceDB",
    "DanceRecord",
    "DanceVersion",
    "IterationRecord",
    "CurationAction",
    "DanceStatus",
    "get_dance_db",
    # Dance safety
    "DanceSafetyGovernor",
    "DanceSafetyLevel",
    "DanceThresholds",
    "DanceSessionState",
    "get_dance_safety_governor",
]
