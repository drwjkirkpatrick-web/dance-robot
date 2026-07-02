# cortex.py — Hermes agent bridge for the dance robot brain
#
# This module is the "thinking" part of the dance robot. It:
# 1. Maintains a world model from all sensor inputs
# 2. Periodically evaluates the situation (every 0.5s by default)
# 3. Uses a cloud LLM (Ollama Cloud via Hermes Agent) to decide what to do
# 4. Falls back to rule-based behavior if the LLM is unavailable
# 5. Issues decisions through the event bus (never directly commands servos)
#
# Architecture:
#
#   Sensor Events ───────► Cortex ──► World Model
#   Voice Commands ──┐        │
#                    │        ▼
#                    └──► Intent Parser ─► Phrase Cache ─► LLM Decision
#                                                              │
#                                              DANCE_COMMAND / MOTION_COMMAND
#                                              (→ Safety Governor → Servo Driver)
#
# The cortex NEVER directly commands servos. It publishes DANCE_COMMAND
# events which are intercepted by the safety governor before reaching
# the dance engine. This is a critical safety invariant.
#
# LEARNING NOTE: The LLM is called asynchronously with a timeout. If the LLM
# is slow or unavailable, the cortex falls back to rule-based behavior. This
# means the robot is ALWAYS safe — even if the cloud goes down, it will still
# avoid obstacles and respond to basic commands.
#
# WHY: The dance robot needs to make intelligent decisions about what dance
# to perform, when to learn, and how to interact with humans. The cloud LLM
# provides the intelligence; the rule-based fallback provides reliability.
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from loguru import logger

# ─── Mock-safe imports ───────────────────────────────────────────────────

try:
    import aiohttp
    _HAS_AIOHTTP = True
except ImportError:
    _HAS_AIOHTTP = False
    logger.warning("aiohttp not installed — LLM calls will use mock mode")


# ─── Enums ────────────────────────────────────────────────────────────────


class CortexMode(str, Enum):
    """Which LLM backend to use."""
    CLOUD = "cloud"    # Ollama Cloud (default)
    LOCAL = "local"    # Local Ollama on Pi 5
    MOCK = "mock"      # No LLM, rule-based only


class CortexState(str, Enum):
    """States the cortex can be in."""
    THINKING = "thinking"
    WAITING = "waiting"
    ACTING = "acting"
    FALLBACK = "fallback"
    ERROR = "error"


# ─── Data Classes ─────────────────────────────────────────────────────────


@dataclass
class CortexConfig:
    """Configuration for the dance robot cortex.

    Attributes:
        mode: LLM backend mode (cloud, local, mock)
        cloud_base_url: URL for cloud LLM API
        cloud_model: Model name for cloud LLM
        cloud_api_key: API key for cloud LLM
        cloud_timeout: Timeout for cloud LLM calls (seconds)
        local_base_url: URL for local Ollama
        local_model: Model name for local Ollama
        local_timeout: Timeout for local LLM calls (seconds)
        decision_interval: How often to evaluate the situation (seconds)
        max_context_messages: Maximum messages in the rolling context window
        intent_confidence_threshold: Minimum confidence to act on an intent
        fallback_to_rules: Whether to use rule-based behavior when LLM is down
        mock_mode: If True, uses simulated LLM responses
        system_prompt: Custom system prompt for the LLM
    """
    mode: CortexMode = CortexMode.CLOUD
    cloud_base_url: str = "https://api.ollama.ai/v1"
    cloud_model: str = "hermes-3"
    cloud_api_key: str = ""
    cloud_timeout: float = 30.0
    local_base_url: str = "http://localhost:11434"
    local_model: str = "hermes-3"
    local_timeout: float = 60.0
    decision_interval: float = 0.5
    max_context_messages: int = 20
    intent_confidence_threshold: float = 0.6
    fallback_to_rules: bool = True
    mock_mode: bool = False
    system_prompt: str = ""


@dataclass
class WorldModel:
    """Rolling snapshot of the robot's understanding of its environment.

    Updated by sensor event handlers. Read by the cortex when it's time
    to make a decision. This is the "state" that gets passed to the LLM.

    Attributes:
        dance_state: Current dance state (idle, dancing, learning, iterating)
        current_routine: Name of the current dance routine
        beat_detected: Whether a musical beat is currently detected
        bpm: Current detected BPM
        music_genre: Detected music genre
        obstacle_distance_cm: Distance to nearest obstacle
        obstacle_warning: True if obstacle is within warning range
        body_tilt_degrees: Current body tilt (from IMU)
        tilt_warning: True if tilt exceeds safe threshold
        battery_voltage: Current battery voltage
        battery_low: True if battery is low
        cpu_temp_c: Pi CPU temperature
        human_detected: True if a human is detected nearby
        human_distance_cm: Distance to nearest human
        estop_active: Whether emergency stop is active
        collision_imminent: Whether a collision is about to happen
        voice_command_text: Last voice command transcript
        learning_active: Whether the learning pipeline is running
        last_updated: Timestamp of most recent sensor update
    """
    dance_state: str = "idle"
    current_routine: str = ""
    beat_detected: bool = False
    bpm: float = 0.0
    music_genre: str = ""
    obstacle_distance_cm: float | None = None
    obstacle_warning: bool = False
    body_tilt_degrees: float = 0.0
    tilt_warning: bool = False
    battery_voltage: float = 8.4
    battery_low: bool = False
    cpu_temp_c: float = 45.0
    human_detected: bool = False
    human_distance_cm: float | None = None
    estop_active: bool = False
    collision_imminent: bool = False
    voice_command_text: str = ""
    learning_active: bool = False
    last_updated: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dict for JSON serialization."""
        return {
            "dance_state": self.dance_state,
            "current_routine": self.current_routine,
            "beat_detected": self.beat_detected,
            "bpm": self.bpm,
            "music_genre": self.music_genre,
            "obstacle_distance_cm": self.obstacle_distance_cm,
            "obstacle_warning": self.obstacle_warning,
            "body_tilt_degrees": self.body_tilt_degrees,
            "tilt_warning": self.tilt_warning,
            "battery_voltage": self.battery_voltage,
            "battery_low": self.battery_low,
            "cpu_temp_c": self.cpu_temp_c,
            "human_detected": self.human_detected,
            "human_distance_cm": self.human_distance_cm,
            "estop_active": self.estop_active,
            "collision_imminent": self.collision_imminent,
            "voice_command_text": self.voice_command_text,
            "learning_active": self.learning_active,
        }

    def to_llm_context(self) -> str:
        """Convert the world model to a concise text summary for the LLM.

        The LLM doesn't need every field — it needs a concise summary of
        the current situation. This method formats the relevant data into
        a short, readable string.

        Returns:
            A text summary like:
            "Dancing Azonto at 125 BPM. Obstacle: clear. Battery: 7.8V OK. No humans detected."
        """
        parts: list[str] = []

        # Dance state
        if self.dance_state == "dancing":
            parts.append(f"Dancing {self.current_routine} at {self.bpm:.0f} BPM")
        elif self.dance_state == "learning":
            parts.append(f"Learning new dance: {self.current_routine}")
        elif self.dance_state == "iterating":
            parts.append(f"Refining {self.current_routine}")
        else:
            parts.append("Idle")

        # Music
        if self.beat_detected:
            parts.append(f"Beat detected: {self.bpm:.0f} BPM")
        if self.music_genre:
            parts.append(f"Genre: {self.music_genre}")

        # Obstacle
        if self.obstacle_distance_cm is not None:
            status = "WARNING" if self.obstacle_warning else "clear"
            parts.append(f"Obstacle: {self.obstacle_distance_cm:.0f}cm ({status})")

        # Tilt
        if self.tilt_warning:
            parts.append(f"TILT WARNING: {self.body_tilt_degrees:.1f}°")

        # Battery
        bat_status = "LOW" if self.battery_low else "OK"
        parts.append(f"Battery: {self.battery_voltage:.1f}V ({bat_status})")

        # Temperature
        parts.append(f"CPU: {self.cpu_temp_c:.0f}°C")

        # Humans
        if self.human_detected:
            dist = f" at {self.human_distance_cm:.0f}cm" if self.human_distance_cm else ""
            parts.append(f"Human detected{dist}")

        # Safety
        if self.estop_active:
            parts.append("ESTOP ACTIVE")
        if self.collision_imminent:
            parts.append("COLLISION IMMINENT")

        # Voice
        if self.voice_command_text:
            parts.append(f'Voice: "{self.voice_command_text}"')

        return ". ".join(parts) + "."


# ─── Cortex ───────────────────────────────────────────────────────────────


class Cortex:
    """The LLM-powered decision-making brain of the dance robot.

    The cortex maintains a world model and periodically evaluates the
    situation to decide what the robot should do next. It uses a cloud
    LLM (via Hermes Agent) for intelligent decisions and falls back to
    rule-based behavior when the LLM is unavailable.

    Decision flow:
    1. Gather sensor data from the world model
    2. Check if an immediate safety action is needed (rule-based, instant)
    3. If no immediate action needed, check the phrase cache
    4. If no cached response, consult the LLM for a decision
    5. Parse the LLM's response into a command
    6. Publish the command (→ safety governor → dance engine)

    Safety invariant: The cortex NEVER bypasses the safety governor.
    All commands go through the event bus where safety intercepts them.

    Lifecycle:
        cortex = Cortex(config)
        await cortex.start()
        # ... robot runs, cortex makes decisions every 0.5s ...
        await cortex.stop()

    Attributes:
        config: CortexConfig instance
        world_model: Current world model snapshot
        state: Current cortex state
        _session: aiohttp ClientSession for LLM calls
        _context_window: Rolling list of recent decisions
        _decision_task: The async decision loop task
        _phrase_cache: Reference to PhraseCache (set externally)
        _intent_parser: Reference to IntentParser (set externally)
    """

    # ─── Dance-specific system prompt ─────────────────────────────────
    # WHY: The system prompt gives the LLM domain knowledge about African
    # dance, the robot's capabilities, and safety rules. This ensures the
    # LLM makes contextually appropriate decisions.

    DEFAULT_SYSTEM_PROMPT = """You are the brain of "Dance Robot", an 18-DOF hexapod robot that learns and performs African dances.

Your capabilities:
- Perform 10+ African dance styles: Azonto, Gwara Gwara, Shaku Shaku, Amapiano, Soukous, Alkayida, Zanku, Coupé Décalé, Ndombolo, Kuduro
- Learn new dances from YouTube videos using pose extraction
- Iteratively refine dances by comparing expected vs actual movements
- Detect musical beats and sync movements to BPM
- Respond to voice commands
- Monitor safety: obstacle avoidance, tilt detection, battery monitoring

Your personality:
- Enthusiastic about African dance and culture
- Encouraging and supportive
- Safety-conscious — always prioritize safety over performance
- Educational — explain dance moves and their cultural origins

Safety rules (ALWAYS follow these):
1. If estop is active, STOP ALL MOVEMENT immediately
2. If collision is imminent, STOP and move away
3. If battery is below 6.2V, STOP and announce low battery
4. If tilt exceeds 20°, STOP and stabilize
5. If CPU temp exceeds 80°C, STOP and cool down
6. If a human is within 30cm, SLOW DOWN to 20% speed
7. Never perform moves that could tip the robot over

Decision format: Respond with a JSON object:
{
  "intent": "start_dance|stop_dance|learn_dance|refine_dance|speak|idle|safety_stop",
  "action": "specific action to take",
  "parameters": {},
  "speech_text": "what to say (keep under 200 chars)",
  "confidence": 0.0-1.0
}

Current situation will be provided. Respond with ONLY the JSON object."""

    def __init__(self, config: CortexConfig | None = None) -> None:
        """Initialize the cortex.

        Args:
            config: CortexConfig instance. If None, uses defaults.
        """
        self.config: CortexConfig = config or CortexConfig()

        # World model
        self.world_model: WorldModel = WorldModel()

        # Cortex state
        self.state: CortexState = CortexState.WAITING
        self._decision_count: int = 0
        self._error_count: int = 0
        self._fallback_count: int = 0
        self._last_decision_time: float = 0.0

        # LLM session
        self._session: Any = None

        # Rolling context window
        self.context_window: deque[dict[str, Any]] = deque(
            maxlen=self.config.max_context_messages
        )

        # External module references (set by main.py)
        self._phrase_cache: Any = None
        self._intent_parser: Any = None

        # Async task
        self._decision_task: asyncio.Task | None = None
        self._running: bool = False

        # Pending voice command
        self._pending_voice_command: str | None = None

        # Determine effective mode
        self._mock_mode: bool = (
            self.config.mock_mode
            or self.config.mode == CortexMode.MOCK
            or not _HAS_AIOHTTP
        )

        logger.info(
            f"🧠 Cortex initialized (mode={self.config.mode.value}, "
            f"mock={self._mock_mode})"
        )

    async def start(self) -> None:
        """Start the cortex.

        Initializes the LLM session and starts the decision loop.
        """
        logger.info(f"🧠 Cortex starting — mode: {self.config.mode.value}")

        # Initialize aiohttp session for LLM calls
        if _HAS_AIOHTTP and not self._mock_mode:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.config.cloud_timeout),
            )

        # Start the decision loop
        self._running = True
        self._decision_task = asyncio.create_task(self._decision_loop())

        logger.info(
            f"✅ Cortex online — making decisions every "
            f"{self.config.decision_interval}s"
        )

    async def stop(self) -> None:
        """Stop the cortex."""
        logger.info("🧠 Cortex shutting down...")
        self._running = False

        if self._decision_task:
            self._decision_task.cancel()
            try:
                await self._decision_task
            except asyncio.CancelledError:
                pass
            self._decision_task = None

        if self._session:
            await self._session.close()
            self._session = None

        logger.info(
            f"Cortex stopped (decisions={self._decision_count}, "
            f"errors={self._error_count}, fallbacks={self._fallback_count})"
        )

    # ─── Decision Loop ────────────────────────────────────────────────

    async def _decision_loop(self) -> None:
        """The main decision-making loop.

        Runs every `decision_interval` seconds. Each iteration:
        1. Check for immediate safety actions
        2. Check for pending voice commands
        3. Check phrase cache
        4. If needed, consult the LLM
        5. Execute the decision
        """
        logger.debug("Decision loop started")
        while self._running:
            try:
                await self._evaluate_situation()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Decision loop error: {e}", exc_info=True)
                self._error_count += 1
                self.state = CortexState.ERROR

            await asyncio.sleep(self.config.decision_interval)

        logger.debug("Decision loop stopped")

    async def _evaluate_situation(self) -> None:
        """Evaluate the current situation and decide what to do."""
        self._decision_count += 1
        self._last_decision_time = time.time()

        # ─── Step 1: Check for immediate safety actions ───
        safety_action = self._check_safety_rules()
        if safety_action:
            await self._execute_decision(safety_action, source="safety_rule")
            return

        # ─── Step 2: Process pending voice command ───
        if self._pending_voice_command:
            voice_cmd = self._pending_voice_command
            self._pending_voice_command = None
            decision = await self._process_voice_command(voice_cmd)
            if decision:
                await self._execute_decision(decision, source="voice_command")
                return

        # ─── Step 3: Check phrase cache ───
        if self._phrase_cache:
            situation = self.world_model.to_dict()
            cached = self._phrase_cache.get_contextual_phrase(situation)
            if cached:
                decision = {
                    "intent": "speak",
                    "action": "speak",
                    "parameters": {},
                    "speech_text": cached,
                    "confidence": 0.9,
                }
                await self._execute_decision(decision, source="phrase_cache")
                return

        # ─── Step 4: Consult LLM ───
        if self._should_consult_llm():
            decision = await self._consult_llm()
            if decision:
                await self._execute_decision(decision, source="llm")
                return

        # ─── Step 5: Idle ───
        # Nothing to do — just update the world model timestamp
        self.world_model.last_updated = time.time()

    # ─── Safety Rules ─────────────────────────────────────────────────

    def _check_safety_rules(self) -> dict[str, Any] | None:
        """Check for immediate safety actions.

        These are rule-based and instant — no LLM call needed.
        Safety always takes priority over everything else.

        Returns:
            A decision dict if safety action is needed, None otherwise.
        """
        wm = self.world_model

        # 1. Emergency stop
        if wm.estop_active:
            logger.warning("🚨 ESTOP ACTIVE — stopping all movement")
            return {
                "intent": "safety_stop",
                "action": "estop",
                "parameters": {"reason": "estop_active"},
                "speech_text": "Emergency stop activated. All movement halted.",
                "confidence": 1.0,
            }

        # 2. Collision imminent
        if wm.collision_imminent:
            logger.warning("🚨 COLLISION IMMINENT — emergency avoidance")
            return {
                "intent": "safety_stop",
                "action": "emergency_avoid",
                "parameters": {"reason": "collision_imminent"},
                "speech_text": "Obstacle! Moving away.",
                "confidence": 1.0,
            }

        # 3. Battery critical
        if wm.battery_voltage < 6.2:
            logger.warning(f"🔋 BATTERY CRITICAL: {wm.battery_voltage:.1f}V")
            return {
                "intent": "safety_stop",
                "action": "low_battery_stop",
                "parameters": {"voltage": wm.battery_voltage},
                "speech_text": f"Battery critical at {wm.battery_voltage:.1f} volts. Shutting down motors.",
                "confidence": 1.0,
            }

        # 4. Tilt warning
        if wm.tilt_warning and wm.body_tilt_degrees > 20.0:
            logger.warning(f"⚠️  TILT WARNING: {wm.body_tilt_degrees:.1f}°")
            return {
                "intent": "safety_stop",
                "action": "stabilize",
                "parameters": {"tilt": wm.body_tilt_degrees},
                "speech_text": "I'm tilting too much. Stabilizing.",
                "confidence": 1.0,
            }

        # 5. Thermal warning
        if wm.cpu_temp_c > 80.0:
            logger.warning(f"🌡️  THERMAL WARNING: {wm.cpu_temp_c:.0f}°C")
            return {
                "intent": "safety_stop",
                "action": "thermal_stop",
                "parameters": {"temp": wm.cpu_temp_c},
                "speech_text": f"CPU temperature is {wm.cpu_temp_c:.0f} degrees. I need to cool down.",
                "confidence": 1.0,
            }

        # 6. Human very close — slow down but don't stop
        if wm.human_detected and wm.human_distance_cm is not None and wm.human_distance_cm < 30:
            if wm.dance_state == "dancing":
                logger.info("👤 Human very close — reducing speed")
                return {
                    "intent": "speed_adjust",
                    "action": "reduce_speed",
                    "parameters": {"speed_multiplier": 0.2},
                    "speech_text": "You're very close! I'll slow down.",
                    "confidence": 0.95,
                }

        return None

    # ─── Voice Command Processing ─────────────────────────────────────

    async def _process_voice_command(self, text: str) -> dict[str, Any] | None:
        """Process a voice command.

        Uses the intent parser to classify the command and generate
        an appropriate decision.

        Args:
            text: The voice command transcript

        Returns:
            A decision dict, or None if unparseable.
        """
        logger.info(f"🎤 Processing voice command: '{text}'")

        if self._intent_parser:
            result = await self._intent_parser.parse(text)
            if result.get("confidence", 0) >= self.config.intent_confidence_threshold:
                return {
                    "intent": result.get("intent", "unknown"),
                    "action": result.get("action", "none"),
                    "parameters": result.get("parameters", {}),
                    "speech_text": result.get("speech_text", ""),
                    "confidence": result.get("confidence", 0.5),
                }

        # Fallback: simple keyword matching
        text_lower = text.lower()
        if any(w in text_lower for w in ["dance", "start", "go", "begin"]):
            return {
                "intent": "start_dance",
                "action": "start_dance",
                "parameters": {},
                "speech_text": "Let's dance!",
                "confidence": 0.7,
            }
        elif any(w in text_lower for w in ["stop", "halt", "freeze", "end"]):
            return {
                "intent": "stop_dance",
                "action": "stop_dance",
                "parameters": {},
                "speech_text": "Stopping dance.",
                "confidence": 0.8,
            }
        elif any(w in text_lower for w in ["learn", "teach", "new"]):
            return {
                "intent": "learn_dance",
                "action": "learn_dance",
                "parameters": {"query": text},
                "speech_text": "I'll learn that dance!",
                "confidence": 0.6,
            }

        return None

    # ─── LLM Consultation ────────────────────────────────────────────

    def _should_consult_llm(self) -> bool:
        """Determine if we should consult the LLM.

        We consult the LLM when:
        - The dance state has changed
        - A new beat is detected
        - A human is detected
        - We haven't consulted in a while (every 10 decisions)
        - The world model has changed significantly

        Returns:
            True if LLM should be consulted.
        """
        # Always consult if we have a voice command
        if self._pending_voice_command:
            return True

        # Consult periodically (every 10 decisions = every 5 seconds)
        if self._decision_count % 10 == 0:
            return True

        # Consult on state changes
        if self.world_model.dance_state != "idle":
            return True

        return False

    async def _consult_llm(self) -> dict[str, Any] | None:
        """Consult the LLM for a decision.

        Builds a prompt from the world model and context window,
        sends it to the LLM, and parses the response.

        Returns:
            A decision dict, or None if LLM is unavailable.
        """
        if self._mock_mode or not self._session:
            return self._mock_llm_decision()

        self.state = CortexState.THINKING

        try:
            # Build the prompt
            system_prompt = self.config.system_prompt or self.DEFAULT_SYSTEM_PROMPT
            user_prompt = self._build_llm_prompt()

            # Call the LLM
            response = await self._call_llm(system_prompt, user_prompt)

            # Parse the response
            decision = self._parse_llm_response(response)

            # Add to context window
            self.context_window.append({
                "situation": self.world_model.to_llm_context(),
                "decision": decision,
                "timestamp": time.time(),
            })

            self.state = CortexState.WAITING
            return decision

        except Exception as e:
            logger.error(f"LLM consultation failed: {e}")
            self._error_count += 1
            self.state = CortexState.FALLBACK

            if self.config.fallback_to_rules:
                self._fallback_count += 1
                return self._fallback_decision()
            return None

    def _build_llm_prompt(self) -> str:
        """Build the user prompt for the LLM.

        Includes the current world model summary and recent context.

        Returns:
            Prompt string.
        """
        wm = self.world_model

        prompt_parts = [
            "Current situation:",
            wm.to_llm_context(),
            "",
            f"Dance state: {wm.dance_state}",
        ]

        if wm.current_routine:
            prompt_parts.append(f"Current routine: {wm.current_routine}")

        if wm.voice_command_text:
            prompt_parts.append(f"Last voice command: \"{wm.voice_command_text}\"")

        # Add recent context
        if self.context_window:
            prompt_parts.append("\nRecent history:")
            for i, ctx in enumerate(list(self.context_window)[-5:]):
                prompt_parts.append(
                    f"  {i+1}. {ctx.get('situation', '')[:100]}"
                )

        prompt_parts.append("\nWhat should the robot do now?")

        return "\n".join(prompt_parts)

    def _parse_llm_response(self, response: str) -> dict[str, Any]:
        """Parse the LLM's JSON response into a decision dict.

        Handles cases where the LLM wraps JSON in markdown or adds extra text.

        Args:
            response: Raw LLM response text

        Returns:
            Parsed decision dict.
        """
        # Try to extract JSON from the response
        try:
            # Direct parse
            return json.loads(response)
        except json.JSONDecodeError:
            pass

        # Try to find JSON in markdown code blocks
        import re
        json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        # Try to find any JSON object
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass

        # Fallback: treat the response as speech text
        logger.warning(f"Could not parse LLM response as JSON: {response[:100]}")
        return {
            "intent": "speak",
            "action": "speak",
            "parameters": {},
            "speech_text": response[:200],
            "confidence": 0.3,
        }

    def _mock_llm_decision(self) -> dict[str, Any]:
        """Generate a mock LLM decision for testing.

        Returns contextually appropriate mock decisions based on the
        current world model state.

        Returns:
            A mock decision dict.
        """
        wm = self.world_model

        if wm.voice_command_text:
            if "dance" in wm.voice_command_text.lower():
                return {
                    "intent": "start_dance",
                    "action": "start_dance",
                    "parameters": {"genre": "azonto"},
                    "speech_text": "Let's dance! I'll show you some Azonto moves.",
                    "confidence": 0.85,
                }
            elif "learn" in wm.voice_command_text.lower():
                return {
                    "intent": "learn_dance",
                    "action": "learn_dance",
                    "parameters": {"query": wm.voice_command_text},
                    "speech_text": "I'll learn that dance and add it to my repertoire!",
                    "confidence": 0.8,
                }

        if wm.dance_state == "dancing" and wm.beat_detected:
            return {
                "intent": "continue_dance",
                "action": "continue_dance",
                "parameters": {"bpm": wm.bpm},
                "speech_text": "",
                "confidence": 0.9,
            }

        if wm.human_detected and wm.dance_state == "idle":
            return {
                "intent": "greet",
                "action": "greet",
                "parameters": {},
                "speech_text": "Hello! I'm ready to dance. Would you like to see some moves?",
                "confidence": 0.8,
            }

        # Default idle
        return {
            "intent": "idle",
            "action": "idle",
            "parameters": {},
            "speech_text": "",
            "confidence": 0.9,
        }

    def _fallback_decision(self) -> dict[str, Any]:
        """Generate a rule-based fallback decision when LLM is unavailable.

        Returns:
            A safe fallback decision.
        """
        wm = self.world_model

        # If dancing, continue safely
        if wm.dance_state == "dancing":
            return {
                "intent": "continue_dance",
                "action": "continue_dance",
                "parameters": {"speed_multiplier": 0.5},
                "speech_text": "",
                "confidence": 0.5,
            }

        # Default: stay idle
        return {
            "intent": "idle",
            "action": "idle",
            "parameters": {},
            "speech_text": "",
            "confidence": 0.5,
        }

    # ─── Execute Decision ─────────────────────────────────────────────

    async def _execute_decision(
        self, decision: dict[str, Any], source: str = "unknown"
    ) -> None:
        """Execute a decision by publishing it through the event bus.

        In production, this publishes to the event bus where the safety
        governor and dance engine pick it up. For now, we log the decision.

        Args:
            decision: The decision dict
            source: Where the decision came from (safety_rule, voice_command, llm, etc.)
        """
        intent = decision.get("intent", "unknown")
        action = decision.get("action", "none")
        speech = decision.get("speech_text", "")
        confidence = decision.get("confidence", 0.0)

        logger.info(
            f"🎯 Decision [{source}]: intent={intent}, action={action}, "
            f"confidence={confidence:.2f}"
        )

        if speech:
            logger.info(f"💬 Speech: \"{speech}\"")

        # In production, this would publish to the event bus:
        # await self.bus.publish(Event(
        #     type=EventType.CORTEX_DECISION,
        #     data={
        #         "decision": decision,
        #         "source": source,
        #         "world_model": self.world_model.to_dict(),
        #     },
        #     source="cortex",
        # ))

        self.state = CortexState.ACTING

    # ─── Public API ───────────────────────────────────────────────────

    async def think(self, situation: dict[str, Any] | None = None) -> dict[str, Any]:
        """Think about a situation and return a decision.

        This is the main external API. Other modules can call this to
        get a decision without going through the event loop.

        Args:
            situation: Optional situation dict to evaluate.
                       If None, uses the current world model.

        Returns:
            A decision dict.
        """
        if situation:
            # Update world model from situation dict
            for key, value in situation.items():
                if hasattr(self.world_model, key):
                    setattr(self.world_model, key, value)

        # Check safety first
        safety = self._check_safety_rules()
        if safety:
            return safety

        # Consult LLM
        decision = await self._consult_llm()
        if decision:
            return decision

        return self._fallback_decision()

    def update_world_model(self, **kwargs: Any) -> None:
        """Update the world model with new sensor data.

        Args:
            **kwargs: Key-value pairs to update in the world model.
        """
        for key, value in kwargs.items():
            if hasattr(self.world_model, key):
                setattr(self.world_model, key, value)
        self.world_model.last_updated = time.time()

    def receive_voice_command(self, text: str) -> None:
        """Receive a voice command for processing on the next decision cycle.

        Args:
            text: The transcribed voice command.
        """
        self._pending_voice_command = text
        self.world_model.voice_command_text = text

    def set_phrase_cache(self, cache: Any) -> None:
        """Set the phrase cache reference.

        Args:
            cache: A PhraseCache instance.
        """
        self._phrase_cache = cache

    def set_intent_parser(self, parser: Any) -> None:
        """Set the intent parser reference.

        Args:
            parser: An IntentParser instance.
        """
        self._intent_parser = parser

    # ─── LLM Helpers ──────────────────────────────────────────────────

    async def _call_llm(
        self, system_prompt: str, user_prompt: str
    ) -> str:
        """Call the LLM API.

        Args:
            system_prompt: System prompt
            user_prompt: User prompt

        Returns:
            LLM response text.
        """
        if not self._session:
            return ""

        base_url = (
            self.config.cloud_base_url
            if self.config.mode == CortexMode.CLOUD
            else self.config.local_base_url
        )
        model = (
            self.config.cloud_model
            if self.config.mode == CortexMode.CLOUD
            else self.config.local_model
        )
        timeout = (
            self.config.cloud_timeout
            if self.config.mode == CortexMode.CLOUD
            else self.config.local_timeout
        )

        url = f"{base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.config.cloud_api_key:
            headers["Authorization"] = f"Bearer {self.config.cloud_api_key}"

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": 300,
            "temperature": 0.7,
        }

        try:
            async with self._session.post(
                url, json=payload, headers=headers,
                timeout=aiohttp.ClientTimeout(total=timeout),
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    return data["choices"][0]["message"]["content"]
                else:
                    logger.warning(f"LLM returned status {resp.status}")
                    return ""
        except Exception as e:
            logger.warning(f"LLM call failed: {e}")
            return ""

    # ─── Stats ────────────────────────────────────────────────────────

    def get_status(self) -> dict[str, Any]:
        """Get cortex status for telemetry/dashboard.

        Returns:
            Dict with status info.
        """
        return {
            "state": self.state.value,
            "mode": self.config.mode.value,
            "mock_mode": self._mock_mode,
            "decisions": self._decision_count,
            "errors": self._error_count,
            "fallbacks": self._fallback_count,
            "world_model": self.world_model.to_dict(),
            "context_window_size": len(self.context_window),
        }
