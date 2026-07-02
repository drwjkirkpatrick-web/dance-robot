# intent_parser.py — Intent classification for the dance robot
#
# This module classifies the robot's current situation into an intent
# that the cortex can act on. It combines sensor data, voice commands,
# and dance state to determine what the robot should do.
#
# Priority order (first match wins):
#   1. Safety (estop, collision, battery_critical, tilt_warning)
#   2. Voice command
#   3. Dance state (dancing, learning, iterating)
#   4. Sensor event (beat detected, human nearby)
#   5. Idle
#
# Architecture:
#
#   Sensor Data ──┐
#   Voice Command ─┼──► IntentParser.classify() ──► intent string
#   Dance State  ─┘                                    │
#                                                     ▼
#                                              Cortex.think()
#
# The parser uses a priority-ordered rule system. Safety always wins.
# After safety, voice commands take precedence. Dance state and sensor
# events are evaluated in order of importance.
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from loguru import logger


# ─── Data Classes ─────────────────────────────────────────────────────────


@dataclass
class IntentConfig:
    """Configuration for the intent parser.

    Attributes:
        confidence_threshold: Minimum confidence to accept an intent
        mock_mode: If True, returns simulated intents
    """
    confidence_threshold: float = 0.6
    mock_mode: bool = False


@dataclass
class Situation:
    """A structured representation of the robot's current situation.

    This is the input to the intent parser. It combines all relevant
    sensor data, voice commands, and dance state into a single object.

    Attributes:
        estop_active: Emergency stop is active
        collision_imminent: Collision about to happen
        battery_voltage: Current battery voltage
        battery_critical: Battery is critically low
        tilt_angle: Current body tilt in degrees
        tilt_warning: Tilt exceeds safe threshold
        human_distance: Distance to nearest human in cm
        obstacle_distance: Distance to nearest obstacle in cm
        cpu_temp: CPU temperature in Celsius
        voice_command_text: Last voice command transcript
        dance_state: Current dance state (idle, dancing, learning, iterating)
        beat_detected: Whether a musical beat is detected
        music_genre: Detected music genre
        learning_active: Whether learning pipeline is running
        current_routine: Name of current dance routine
        bpm: Current detected BPM
    """
    estop_active: bool = False
    collision_imminent: bool = False
    battery_voltage: float = 8.4
    battery_critical: bool = False
    tilt_angle: float = 0.0
    tilt_warning: bool = False
    human_distance: float | None = None
    obstacle_distance: float | None = None
    cpu_temp: float = 45.0
    voice_command_text: str = ""
    dance_state: str = "idle"
    beat_detected: bool = False
    music_genre: str = ""
    learning_active: bool = False
    current_routine: str = ""
    bpm: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Situation:
        """Create a Situation from a dict (e.g., from world model)."""
        return cls(
            estop_active=data.get("estop_active", False),
            collision_imminent=data.get("collision_imminent", False),
            battery_voltage=data.get("battery_voltage", 8.4),
            battery_critical=data.get("battery_critical", False),
            tilt_angle=data.get("body_tilt_degrees", 0.0),
            tilt_warning=data.get("tilt_warning", False),
            human_distance=data.get("human_distance_cm"),
            obstacle_distance=data.get("obstacle_distance_cm"),
            cpu_temp=data.get("cpu_temp_c", 45.0),
            voice_command_text=data.get("voice_command_text", ""),
            dance_state=data.get("dance_state", "idle"),
            beat_detected=data.get("beat_detected", False),
            music_genre=data.get("music_genre", ""),
            learning_active=data.get("learning_active", False),
            current_routine=data.get("current_routine", ""),
            bpm=data.get("bpm", 0.0),
        )


# ─── IntentParser ─────────────────────────────────────────────────────────


class IntentParser:
    """Classify the robot's situation into an actionable intent.

    Uses a priority-ordered rule system:
    1. Safety (always wins)
    2. Voice commands
    3. Dance state
    4. Sensor events
    5. Idle

    The parser also handles voice command parsing: extracting the intent
    and parameters from natural language commands.

    Lifecycle:
        parser = IntentParser(config)
        await parser.start()
        intent = parser.classify(situation)
        await parser.stop()

    Attributes:
        config: IntentConfig instance
        _parse_count: Total parses performed
    """

    # ─── Voice command patterns ───────────────────────────────────────
    # WHY: Regex patterns provide fast, deterministic parsing for common
    # voice commands. The LLM is only needed for complex/novel commands.

    VOICE_PATTERNS: list[tuple[re.Pattern, str, dict[str, Any]]] = [
        # Dance commands
        (re.compile(r'\b(start|begin|do|perform)\s+(dance|dancing|routine)\b', re.IGNORECASE),
         "start_dance", {"action": "start_dance"}),
        (re.compile(r'\b(stop|end|halt|finish)\s+(dance|dancing|routine|movement)\b', re.IGNORECASE),
         "stop_dance", {"action": "stop_dance"}),
        (re.compile(r'\b(pause|hold)\s+(dance|dancing)\b', re.IGNORECASE),
         "pause_dance", {"action": "pause_dance"}),
        (re.compile(r'\b(resume|continue|keep)\s+(dance|dancing|going)\b', re.IGNORECASE),
         "resume_dance", {"action": "resume_dance"}),

        # Learning commands
        (re.compile(r'\b(learn|teach|study|acquire)\s+(me\s+)?(a\s+)?(new\s+)?dance\b', re.IGNORECASE),
         "learn_dance", {"action": "learn_dance"}),
        (re.compile(r'\b(learn|teach)\s+(me\s+)?(.+?dance)\b', re.IGNORECASE),
         "learn_dance", {"action": "learn_dance"}),

        # Refinement commands
        (re.compile(r'\b(refine|improve|practice|perfect)\s+(the\s+)?(dance|routine|move)\b', re.IGNORECASE),
         "refine_dance", {"action": "refine_dance"}),

        # Show/list commands
        (re.compile(r'\b(show|list|what|tell)\s+(me\s+)?(your\s+)?(moves|dances|routines|repertoire)\b', re.IGNORECASE),
         "show_moves", {"action": "show_moves"}),
        (re.compile(r'\b(what|which)\s+(dances|moves|routines)\s+(can|do)\s+you\b', re.IGNORECASE),
         "show_moves", {"action": "show_moves"}),

        # Tempo commands
        (re.compile(r'\b(faster|speed\s*up|quicker|increase\s+tempo|accelerate)\b', re.IGNORECASE),
         "faster", {"action": "increase_tempo"}),
        (re.compile(r'\b(slower|slow\s*down|decrease\s+tempo|decelerate)\b', re.IGNORECASE),
         "slower", {"action": "decrease_tempo"}),

        # Volume commands
        (re.compile(r'\b(louder|volume\s*up|increase\s+volume)\b', re.IGNORECASE),
         "louder", {"action": "increase_volume"}),
        (re.compile(r'\b(quieter|volume\s*down|decrease\s+volume|softer)\b', re.IGNORECASE),
         "quieter", {"action": "decrease_volume"}),

        # Status commands
        (re.compile(r'\b(status|how\s+are\s+you|what.*(doing|up)|report)\b', re.IGNORECASE),
         "status", {"action": "report_status"}),

        # Greeting
        (re.compile(r'\b(hello|hi|hey|greetings|good\s+(morning|afternoon|evening))\b', re.IGNORECASE),
         "greeting", {"action": "greet"}),

        # Goodbye
        (re.compile(r'\b(goodbye|bye|see\s+you|later|shut\s*down|power\s*off)\b', re.IGNORECASE),
         "goodbye", {"action": "shutdown"}),

        # Genre-specific
        (re.compile(r'\b(do|perform|dance)\s+(the\s+)?(azonto|gwara|shaku|amapiano|soukous|alkayida|zanku|ndombolo|kuduro)\b', re.IGNORECASE),
         "start_dance", {"action": "start_dance"}),
    ]

    def __init__(self, config: IntentConfig | None = None) -> None:
        """Initialize the intent parser.

        Args:
            config: IntentConfig instance. If None, uses defaults.
        """
        self.config: IntentConfig = config or IntentConfig()
        self._parse_count: int = 0
        self._voice_parse_count: int = 0
        self._failed_count: int = 0

    async def start(self) -> None:
        """Start the intent parser."""
        logger.info("🎯 IntentParser started")

    async def stop(self) -> None:
        """Stop the intent parser."""
        logger.info(
            f"IntentParser stopped "
            f"(parsed={self._parse_count}, voice={self._voice_parse_count}, "
            f"failed={self._failed_count})"
        )

    # ─── Main Classification ──────────────────────────────────────────

    def classify(self, situation: Situation | dict[str, Any]) -> str:
        """Classify a situation into an intent string.

        This is the main entry point. It evaluates the situation in
        priority order and returns the highest-priority intent.

        Args:
            situation: A Situation object or dict with sensor/dance data

        Returns:
            An intent string (e.g., "safety_stop", "start_dance", "idle").
        """
        self._parse_count += 1

        # Convert dict to Situation if needed
        if isinstance(situation, dict):
            situation = Situation.from_dict(situation)

        # ─── Priority 1: Safety (ALWAYS first) ───
        # WHY: Safety checks must happen before anything else. A collision
        # or e-stop overrides all other intents. This is non-negotiable.

        if situation.estop_active:
            return "safety_estop"

        if situation.collision_imminent:
            return "safety_collision"

        if situation.battery_voltage < 6.2 or situation.battery_critical:
            return "safety_battery_critical"

        if situation.tilt_warning and situation.tilt_angle > 20.0:
            return "safety_tilt"

        if situation.cpu_temp > 80.0:
            return "safety_thermal"

        # Obstacle too close
        if situation.obstacle_distance is not None and situation.obstacle_distance < 20:
            return "safety_obstacle"

        # Human too close
        if situation.human_distance is not None and situation.human_distance < 20:
            return "safety_human_close"

        # ─── Priority 2: Voice Command ───
        if situation.voice_command_text:
            intent, params = self.parse_voice_command(situation.voice_command_text)
            if intent != "unknown":
                return intent

        # ─── Priority 3: Dance State ───
        if situation.dance_state == "dancing":
            if situation.beat_detected:
                return "dancing_on_beat"
            return "dancing"

        if situation.dance_state == "learning" or situation.learning_active:
            return "learning"

        if situation.dance_state == "iterating":
            return "iterating"

        # ─── Priority 4: Sensor Events ───
        if situation.beat_detected and situation.music_genre:
            return "beat_with_genre"

        if situation.beat_detected:
            return "beat_detected"

        if situation.human_distance is not None and situation.human_distance < 100:
            return "human_nearby"

        # Obstacle in warning range
        if situation.obstacle_distance is not None and situation.obstacle_distance < 60:
            return "obstacle_warning"

        # Battery getting low
        if situation.battery_voltage < 6.8:
            return "battery_low"

        # ─── Priority 5: Idle ───
        return "idle"

    # ─── Voice Command Parsing ────────────────────────────────────────

    def parse_voice_command(self, text: str) -> tuple[str, dict[str, Any]]:
        """Parse a voice command into an intent and parameters.

        Uses regex patterns for common commands. Falls back to keyword
        matching for less common commands.

        Args:
            text: The voice command transcript

        Returns:
            Tuple of (intent_string, parameters_dict).
        """
        self._voice_parse_count += 1

        if not text or not text.strip():
            self._failed_count += 1
            return "unknown", {}

        # Try regex patterns first
        for pattern, intent, params in self.VOICE_PATTERNS:
            match = pattern.search(text)
            if match:
                # Extract genre if present
                extracted_params = dict(params)
                genre_match = re.search(
                    r'\b(azonto|gwara|shaku|amapiano|soukous|alkayida|zanku|ndombolo|kuduro|coupé décalé)\b',
                    text, re.IGNORECASE,
                )
                if genre_match:
                    extracted_params["genre"] = genre_match.group(1).lower()

                # Extract the dance name for learn commands
                if intent == "learn_dance" and match.lastindex and match.lastindex >= 3:
                    try:
                        extracted_params["query"] = match.group(3)
                    except IndexError:
                        pass

                logger.debug(f"🎯 Voice parsed: '{text}' → {intent}")
                return intent, extracted_params

        # Fallback: keyword matching
        text_lower = text.lower()

        if any(w in text_lower for w in ["dance", "move", "groove", "shake"]):
            return "start_dance", {"action": "start_dance"}
        elif any(w in text_lower for w in ["stop", "halt", "freeze"]):
            return "stop_dance", {"action": "stop_dance"}
        elif any(w in text_lower for w in ["learn", "teach", "new"]):
            return "learn_dance", {"action": "learn_dance", "query": text}
        elif any(w in text_lower for w in ["hello", "hi", "hey"]):
            return "greeting", {"action": "greet"}

        self._failed_count += 1
        logger.debug(f"❌ Could not parse voice command: '{text}'")
        return "unknown", {}

    # ─── Confidence Scoring ───────────────────────────────────────────

    def get_confidence(self, intent: str, situation: Situation | None = None) -> float:
        """Get the confidence score for an intent.

        Higher confidence means we're more sure this is the right intent.
        Safety intents always have 1.0 confidence.

        Args:
            intent: The intent string
            situation: Optional situation for context-aware confidence

        Returns:
            Confidence score (0.0-1.0).
        """
        # Safety intents are always 100% confident
        if intent.startswith("safety_"):
            return 1.0

        # Voice commands have moderate-high confidence
        if intent in ("start_dance", "stop_dance", "learn_dance", "greeting", "goodbye"):
            return 0.85

        # Dance state intents
        if intent in ("dancing", "dancing_on_beat", "learning", "iterating"):
            return 0.9

        # Sensor events
        if intent in ("beat_detected", "beat_with_genre", "human_nearby"):
            return 0.8

        # Idle
        if intent == "idle":
            return 0.7

        return 0.5

    # ─── Stats ────────────────────────────────────────────────────────

    def get_stats(self) -> dict[str, Any]:
        """Get parser statistics.

        Returns:
            Dict with stats.
        """
        return {
            "parse_count": self._parse_count,
            "voice_parse_count": self._voice_parse_count,
            "failed_count": self._failed_count,
            "confidence_threshold": self.config.confidence_threshold,
        }
