# dance_robot.brain — Agent integration (Hermes bridge)
#
# This package handles the AI decision-making for the dance robot:
#   1. cortex.py        — Hermes agent bridge (cloud LLM via Ollama Cloud)
#   2. phrase_cache.py  — 3-tier SQLite phrase cache (dance-specific)
#   3. intent_parser.py — Intent classification from sensor + voice context
#
# Architecture:
#   Sensors → Cortex → WorldModel → IntentParser → PhraseCache → LLM Decision
#                │                                              │
#                └────────── Safety Rules (instant) ←───────────┘
#
# The cortex NEVER directly commands servos. It publishes decisions through
# the event bus where the safety governor intercepts them.
#
# Reference: Weaver at /home/walker/projects/weaver/weaver/brain/ for patterns.

from __future__ import annotations

try:
    from dance_robot.brain.cortex import Cortex, CortexConfig
    _HAS_CORTEX = True
except ImportError:
    _HAS_CORTEX = False

try:
    from dance_robot.brain.phrase_cache import PhraseCache, PhraseCacheConfig
    _HAS_PHRASE_CACHE = True
except ImportError:
    _HAS_PHRASE_CACHE = False

try:
    from dance_robot.brain.intent_parser import IntentParser, IntentConfig
    _HAS_INTENT_PARSER = True
except ImportError:
    _HAS_INTENT_PARSER = False

__all__ = [
    "Cortex",
    "CortexConfig",
    "PhraseCache",
    "PhraseCacheConfig",
    "IntentParser",
    "IntentConfig",
]
