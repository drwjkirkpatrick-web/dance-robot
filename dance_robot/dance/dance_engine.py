# dance_engine.py — Routine execution engine for dance-robot
#
# The dance engine coordinates beat-synced movements for the 18DOF hexapod.
# It takes a dance routine (list of moves) and executes them in time
# with the beat detector, all under the watch of the dance safety governor.
#
# Architecture:
#
#   BeatDetector ──BEAT_DETECTED──→ DanceEngine ──moves──→ DanceSafetyGovernor
#                                                              │
#                                                              ▼ safe angles
#                                                          ServoDriver
#
# A "dance" is a sequence of "dance moves". Each move is:
#   - A set of 18 servo angles (a pose)
#   - A beat count (how many beats to hold this pose)
#   - A transition style (smooth, snap, bounce, wave, afro_shuffle)
#   - Style tags for genre classification
#
# The engine plays moves in sequence, syncing to the beat detector.
# It supports live tempo and intensity adjustment mid-dance.
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from loguru import logger

# ─── Optional numpy import for transition math ────────────────────────────
try:
    import numpy as np  # type: ignore[import-untyped]
    _HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    _HAS_NUMPY = False


# ─── Transition Types ──────────────────────────────────────────────────────


class TransitionType(str, Enum):
    """How to transition between dance poses.

    LEARNING NOTE — Why different transition types?
        Different dance styles call for different movement qualities:
        - SMOOTH: Flowing, continuous motion (soukous, highlife)
        - SNAP: Sharp, immediate position changes (azonto, shaku shaku)
        - BOUNCE: Springy overshoot-and-settle (amapiano, kwaito)
        - WAVE: Sinusoidal oscillation (belly dance, snake-like moves)
        - AFRO_SHUFFLE: Quick alternating leg pattern (gwara gwara, zanku)

        Each transition type uses a different interpolation function
        to create the characteristic "feel" of that dance style.
    """
    SMOOTH = "smooth"          # Cosine-eased interpolation
    SNAP = "snap"              # Immediate jump to target
    BOUNCE = "bounce"          # Overshoot past target, then settle
    WAVE = "wave"              # Sinusoidal oscillation during transition
    AFRO_SHUFFLE = "afro_shuffle"  # Quick alternating leg pattern


# ─── Dance Move ────────────────────────────────────────────────────────────


@dataclass
class DanceMove:
    """A single dance pose held for a number of beats.

    Attributes:
        name: Human-readable name (e.g., "azonto_shoulder", "arms_up")
        angles: 18 servo angles (0-180, 90=center).
            Leg mapping: [leg0_coxa, leg0_femur, leg0_tibia,
                          leg1_coxa, leg1_femur, leg1_tibia, ...]
            Legs: 0=FL, 1=ML, 2=RL, 3=RR, 4=MR, 5=FR
        beats: How many beats to hold this pose.
        transition: How to transition into this pose.
        feet_on_ground: How many feet stay on ground (for safety check).
        height_change: Body height change from previous (mm, for safety).
        style_tags: List of genre/style tags for this move (e.g., ["afrobeat", "azonto"]).
            Used by the dance engine to auto-select appropriate moves for a genre.
    """
    name: str
    angles: list[float]
    beats: int = 1
    transition: TransitionType = TransitionType.SMOOTH
    feet_on_ground: int = 6
    height_change: float = 0.0
    style_tags: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Validate the move after creation."""
        if len(self.angles) != 18:
            raise ValueError(
                f"DanceMove '{self.name}' has {len(self.angles)} angles, "
                f"expected 18 (6 legs × 3 joints)"
            )
        if self.beats < 1:
            raise ValueError(f"DanceMove '{self.name}' beats must be >= 1, got {self.beats}")
        if self.feet_on_ground < 0 or self.feet_on_ground > 6:
            raise ValueError(
                f"DanceMove '{self.name}' feet_on_ground must be 0-6, got {self.feet_on_ground}"
            )


# ─── Dance Routine ─────────────────────────────────────────────────────────


@dataclass
class DanceRoutine:
    """A complete dance routine (sequence of moves).

    Attributes:
        name: Dance name (e.g., "Azonto Groove", "Soukous Party")
        moves: Ordered list of DanceMove objects.
        bpm: Recommended BPM for this dance.
        description: Human-readable description.
        creator: Who made this dance.
        origin_genre: The genre this dance originates from.
        difficulty: 1-5 difficulty rating (1=easy, 5=expert).
    """
    name: str
    moves: list[DanceMove]
    bpm: float = 120.0
    description: str = ""
    creator: str = "dance-robot"
    origin_genre: str = "unknown"
    difficulty: int = 1

    def __post_init__(self) -> None:
        """Validate the routine after creation."""
        if not self.moves:
            raise ValueError(f"DanceRoutine '{self.name}' has no moves")
        if self.bpm <= 0:
            raise ValueError(f"DanceRoutine '{self.name}' BPM must be > 0, got {self.bpm}")
        if self.difficulty < 1 or self.difficulty > 5:
            raise ValueError(
                f"DanceRoutine '{self.name}' difficulty must be 1-5, got {self.difficulty}"
            )

    @property
    def total_beats(self) -> int:
        """Total number of beats in the routine."""
        return sum(m.beats for m in self.moves)

    @property
    def estimated_duration(self) -> float:
        """Estimated duration in seconds based on BPM."""
        return self.total_beats * (60.0 / self.bpm)

    @property
    def move_count(self) -> int:
        """Number of moves in the routine."""
        return len(self.moves)


# ─── Dance Engine ──────────────────────────────────────────────────────────


class DanceEngine:
    """Executes dance routines synced to beats.

    The engine:
    1. Takes a DanceRoutine (list of moves)
    2. Waits for beat events from the beat detector
    3. On each beat, transitions to the next pose
    4. All moves pass through the dance safety governor
    5. Publishes DANCE_STARTED, DANCE_MOVE, DANCE_COMPLETED events

    Usage:
        engine = DanceEngine(safety_governor=safety)
        await engine.start()

        routine = DanceRoutine(name="My Dance", moves=[...], bpm=120)
        await engine.dance(routine)

        await engine.stop()

    Live adjustment:
        During a dance, you can call:
        - engine.set_tempo(new_bpm) — change the beat speed
        - engine.set_intensity(0.5) — scale move amplitudes
    """

    def __init__(
        self,
        safety_governor: Any = None,  # DanceSafetyGovernor | None
        event_callback: Callable[[str, dict[str, Any]], None] | None = None,
        mock_mode: bool = False,
    ) -> None:
        """Initialize the dance engine.

        Args:
            safety_governor: DanceSafetyGovernor instance for move validation.
                If None, moves are executed without safety checks (mock mode).
            event_callback: Optional callback for dance events.
                Called as callback(event_type, event_data) for each event.
            mock_mode: If True, no actual servo commands are sent.
        """
        self._safety = safety_governor
        self._event_callback = event_callback
        self._mock_mode = mock_mode

        # ─── Runtime state ───
        self._running: bool = False
        self._dancing: bool = False
        self._current_routine: DanceRoutine | None = None
        self._move_index: int = 0
        self._beat_count: int = 0
        self._last_angles: list[float] = [90.0] * 18  # Track for transitions

        # ─── Live adjustment state ───
        self._tempo_scale: float = 1.0     # Multiplier for beat interval (1.0 = normal)
        self._intensity: float = 1.0        # 0.0-1.0, scales move amplitudes
        self._paused: bool = False

        # ─── Beat sync ───
        self._beat_queue: asyncio.Queue = asyncio.Queue(maxsize=100)
        self._beat_listener_task: asyncio.Task | None = None

        # ─── Session stats ───
        self._session_start_time: float = 0.0
        self._total_moves_executed: int = 0
        self._total_dances_completed: int = 0

        logger.info("🕺 Dance engine initialized")

    # ─── Lifecycle ───────────────────────────────────────────────────────

    async def start(self) -> None:
        """Start the dance engine.

        This prepares the engine to receive beat events and execute
        dance routines. It does NOT start dancing — call dance() for that.
        """
        if self._running:
            logger.warning("Dance engine already running")
            return

        self._running = True
        self._session_start_time = time.time()

        # Start the beat listener
        self._beat_listener_task = asyncio.create_task(self._beat_listener())

        logger.info("✅ Dance engine started")

    async def stop(self) -> None:
        """Stop the dance engine."""
        self._running = False

        if self._dancing:
            await self.stop_dance()

        if self._beat_listener_task:
            self._beat_listener_task.cancel()
            try:
                await self._beat_listener_task
            except asyncio.CancelledError:
                pass
            self._beat_listener_task = None

        logger.info(
            f"Dance engine stopped (dances={self._total_dances_completed}, "
            f"moves={self._total_moves_executed})"
        )

    # ─── Beat listener ──────────────────────────────────────────────────

    async def _beat_listener(self) -> None:
        """Background task that processes beat events from the queue.

        This runs continuously while the engine is running. When a dance
        is active, it feeds beats to the dance execution loop.
        """
        while self._running:
            try:
                # Wait for a beat event with a timeout so we can check _running
                beat_event = await asyncio.wait_for(self._beat_queue.get(), timeout=1.0)
                # If we're dancing, the dance loop will pick this up
                # (the beat is already in the queue for the dance loop)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    def on_beat(self, beat_data: dict[str, Any]) -> None:
        """Receive a beat event from the beat detector.

        This is the integration point — the beat detector calls this
        method (or it's wired via the event bus) to feed beats to the
        dance engine.

        Args:
            beat_data: Beat event dict with bpm, beat_number, strength, etc.
        """
        if not self._running:
            return

        try:
            self._beat_queue.put_nowait(beat_data)
        except asyncio.QueueFull:
            # If the queue is full, drop the oldest beat to make room
            try:
                self._beat_queue.get_nowait()
                self._beat_queue.put_nowait(beat_data)
            except asyncio.QueueEmpty:
                pass

    # ─── Dancing ────────────────────────────────────────────────────────

    async def dance(self, routine: DanceRoutine) -> bool:
        """Execute a dance routine.

        Args:
            routine: The DanceRoutine to perform.

        Returns:
            True if the dance completed successfully, False if blocked or
            interrupted.
        """
        if not self._running:
            logger.warning("Dance engine not started — call start() first")
            return False

        if self._dancing:
            logger.warning("Already dancing — stop current dance first")
            return False

        # Start safety session
        if self._safety is not None:
            if not self._safety.start_session():
                logger.warning("🛡️ Dance blocked by safety governor — session not allowed")
                return False

        self._dancing = True
        self._current_routine = routine
        self._move_index = 0
        self._beat_count = 0
        self._paused = False

        # Compute beat interval from BPM (with tempo scaling)
        beat_interval = (60.0 / routine.bpm) / self._tempo_scale

        logger.info(
            f"🕺 Starting dance: '{routine.name}' ({routine.move_count} moves, "
            f"{routine.total_beats} beats, {routine.bpm:.0f} BPM, "
            f"~{routine.estimated_duration:.0f}s, difficulty={routine.difficulty}/5)"
        )

        # Publish dance started event
        await self._publish_event("DANCE_STARTED", {
            "routine": routine.name,
            "bpm": routine.bpm,
            "total_beats": routine.total_beats,
            "move_count": routine.move_count,
            "estimated_duration": routine.estimated_duration,
            "creator": routine.creator,
            "origin_genre": routine.origin_genre,
            "difficulty": routine.difficulty,
        })

        # Execute each move
        try:
            for move in routine.moves:
                if not self._dancing:
                    break

                # Wait if paused
                while self._paused and self._dancing:
                    await asyncio.sleep(0.1)

                if not self._dancing:
                    break

                # Execute the move (holds for move.beats beats)
                await self._execute_move(move, beat_interval)

                self._move_index += 1

            # Dance complete
            self._total_dances_completed += 1
            await self._publish_event("DANCE_COMPLETED", {
                "routine": routine.name,
                "moves_executed": self._move_index,
                "beats_played": self._beat_count,
                "total_dances_completed": self._total_dances_completed,
            })

            logger.info(
                f"🕺 Dance complete: '{routine.name}' "
                f"({self._move_index} moves, {self._beat_count} beats)"
            )
            return True

        except asyncio.CancelledError:
            logger.info(f"🕺 Dance cancelled: '{routine.name}'")
            await self._publish_event("DANCE_ABORTED", {
                "reason": "cancelled",
                "routine": routine.name,
            })
            return False

        finally:
            self._dancing = False
            if self._safety is not None:
                self._safety.end_session()

    async def stop_dance(self) -> None:
        """Stop the current dance immediately and return to standing."""
        self._dancing = False
        self._paused = False

        # Return to standing position
        standing = [90.0] * 18
        if not self._mock_mode:
            logger.info("🕺 Returning to standing position")
            # In real mode, this would call servo_driver.smooth_move()
            # For now, just update tracking
        self._last_angles = standing

        logger.info("🕺 Dance stopped — returned to standing")

    async def pause_dance(self) -> None:
        """Pause the current dance (hold current pose)."""
        if self._dancing:
            self._paused = True
            logger.info("🕺 Dance paused")

    async def resume_dance(self) -> None:
        """Resume a paused dance."""
        if self._dancing and self._paused:
            self._paused = False
            logger.info("🕺 Dance resumed")

    # ─── Move execution ─────────────────────────────────────────────────

    async def _execute_move(self, move: DanceMove, beat_interval: float) -> None:
        """Execute a single dance move, holding for the specified beats.

        Args:
            move: The dance move to execute.
            beat_interval: Seconds per beat (60 / BPM), adjusted for tempo.
        """
        # ─── Safety check ───
        safe_angles = move.angles
        if self._safety is not None:
            safe_angles = self._safety.check_move(
                angles=move.angles,
                feet_on_ground=move.feet_on_ground,
                height_change=move.height_change,
            )
            if safe_angles is None:
                logger.warning(f"🕺 Move '{move.name}' blocked by safety — skipping")
                return

        # ─── Apply intensity scaling ───
        # Intensity scales how far from center (90°) the angles go.
        # At intensity=1.0, full range. At intensity=0.5, half range.
        # At intensity=0.0, all angles = 90° (standing still).
        if self._intensity < 1.0:
            safe_angles = self._apply_intensity(safe_angles, self._intensity)

        # ─── Transition to the new pose ───
        hold_time = beat_interval * move.beats
        # Transition takes up to 70% of the first beat, capped at 0.5s
        transition_time = min(beat_interval * 0.7, 0.5)

        # Publish move started event
        await self._publish_event("DANCE_MOVE", {
            "move_name": move.name,
            "move_index": self._move_index,
            "beats": move.beats,
            "transition": move.transition.value,
            "style_tags": move.style_tags,
            "feet_on_ground": move.feet_on_ground,
        })

        # ─── Execute transition ───
        if move.transition == TransitionType.SNAP:
            await self._transition_snap(safe_angles, hold_time)

        elif move.transition == TransitionType.BOUNCE:
            await self._transition_bounce(safe_angles, transition_time, hold_time)

        elif move.transition == TransitionType.WAVE:
            await self._transition_wave(safe_angles, transition_time, hold_time)

        elif move.transition == TransitionType.AFRO_SHUFFLE:
            await self._transition_afro_shuffle(safe_angles, transition_time, hold_time)

        else:  # SMOOTH (default)
            await self._transition_smooth(safe_angles, transition_time, hold_time)

        # ─── Update tracking ───
        self._last_angles = list(safe_angles)
        self._beat_count += move.beats
        self._total_moves_executed += 1

    # ─── Transition implementations ──────────────────────────────────────

    async def _transition_smooth(
        self, target_angles: list[float], transition_time: float, hold_time: float
    ) -> None:
        """Smooth cosine-eased transition to target angles.

        LEARNING NOTE — Cosine easing:
            Linear interpolation moves at constant speed, which looks
            robotic. Cosine easing accelerates gently at the start and
            decelerates at the end, creating a natural, organic feel:

                t_eased = 0.5 * (1 - cos(π * t))

            where t goes from 0 to 1 over the transition duration.
            This is the default for flowing dance styles like soukous.
        """
        if self._mock_mode:
            await asyncio.sleep(transition_time + hold_time - transition_time)
            return

        steps = max(10, int(transition_time * 30))
        for i in range(steps):
            t = i / (steps - 1) if steps > 1 else 1.0
            # Cosine ease: smooth acceleration and deceleration
            eased = 0.5 * (1.0 - math.cos(math.pi * t))
            interp = [
                prev + (target - prev) * eased
                for prev, target in zip(self._last_angles, target_angles)
            ]
            # In real mode, this would call servo_driver.set_angles(interp)
            await asyncio.sleep(transition_time / steps)

        # Hold the pose for the remaining time
        remaining = hold_time - transition_time
        if remaining > 0:
            await asyncio.sleep(remaining)

    async def _transition_snap(
        self, target_angles: list[float], hold_time: float
    ) -> None:
        """Immediate snap to target angles.

        WHY: Sharp, percussive moves (like azonto shoulder pops) need
        instant position changes to match the staccato rhythm.
        """
        if not self._mock_mode:
            # In real mode: servo_driver.set_angles(target_angles)
            pass
        await asyncio.sleep(hold_time)

    async def _transition_bounce(
        self, target_angles: list[float], transition_time: float, hold_time: float
    ) -> None:
        """Bounce transition: overshoot past target, then settle back.

        LEARNING NOTE — Overshoot for bounce:
            A bounce feels springy. We achieve this by:
            1. Moving past the target by ~15% (the "overshoot")
            2. Quickly settling back to the target

            This mimics the physics of a spring: it compresses past
            equilibrium, then rebounds. The overshoot amount is scaled
            by the distance from the previous pose — bigger moves get
            bigger bounces.

            This is characteristic of amapiano and kwaito dance styles
            where the body "bounces" on each beat.
        """
        if self._mock_mode:
            await asyncio.sleep(hold_time)
            return

        # Compute overshoot: go 15% past the target
        overshoot = [
            target + (target - prev) * 0.15
            for prev, target in zip(self._last_angles, target_angles)
        ]
        # Clamp overshoot to [0, 180]
        overshoot = [max(0.0, min(180.0, a)) for a in overshoot]

        # Phase 1: Quick move to overshoot position (40% of transition time)
        phase1_steps = max(8, int(transition_time * 0.4 * 30))
        for i in range(phase1_steps):
            t = i / (phase1_steps - 1) if phase1_steps > 1 else 1.0
            interp = [
                prev + (over - prev) * t
                for prev, over in zip(self._last_angles, overshoot)
            ]
            await asyncio.sleep(transition_time * 0.4 / phase1_steps)

        # Phase 2: Settle back to target (60% of transition time)
        phase2_steps = max(10, int(transition_time * 0.6 * 30))
        for i in range(phase2_steps):
            t = i / (phase2_steps - 1) if phase2_steps > 1 else 1.0
            # Use cosine ease for the settle
            eased = 0.5 * (1.0 - math.cos(math.pi * t))
            interp = [
                over + (target - over) * eased
                for over, target in zip(overshoot, target_angles)
            ]
            await asyncio.sleep(transition_time * 0.6 / phase2_steps)

        remaining = hold_time - transition_time
        if remaining > 0:
            await asyncio.sleep(remaining)

    async def _transition_wave(
        self, target_angles: list[float], transition_time: float, hold_time: float
    ) -> None:
        """Wave transition: sinusoidal oscillation during the move.

        LEARNING NOTE — Sinusoidal wave:
            A wave transition adds a sinusoidal "wobble" on top of the
            interpolation. The wobble amplitude decays over time so the
            pose settles smoothly:

                wobble = sin(2π * t * frequency) * amplitude * (1 - t)

            This creates a fluid, snake-like motion characteristic of
            belly dance and some West African dance styles.
        """
        if self._mock_mode:
            await asyncio.sleep(hold_time)
            return

        steps = max(15, int(transition_time * 40))
        frequency = 2.0  # oscillations during transition
        amplitude = 8.0   # max wobble in degrees

        for i in range(steps):
            t = i / (steps - 1) if steps > 1 else 1.0
            # Linear interpolation base
            interp = [
                prev + (target - prev) * t
                for prev, target in zip(self._last_angles, target_angles)
            ]
            # Add decaying sinusoidal wobble
            wobble = math.sin(2.0 * math.pi * t * frequency) * amplitude * (1.0 - t)
            interp = [a + wobble for a in interp]
            # Clamp
            interp = [max(0.0, min(180.0, a)) for a in interp]
            await asyncio.sleep(transition_time / steps)

        remaining = hold_time - transition_time
        if remaining > 0:
            await asyncio.sleep(remaining)

    async def _transition_afro_shuffle(
        self, target_angles: list[float], transition_time: float, hold_time: float
    ) -> None:
        """Afro shuffle transition: quick alternating leg pattern.

        LEARNING NOTE — Afro shuffle:
            Many African dance styles (gwara gwara, zanku, shaku shaku)
            feature quick alternating leg movements. This transition:

            1. Moves odd-numbered legs (0, 2, 4) to target first
            2. Then moves even-numbered legs (1, 3, 5) to target
            3. Creates a rapid "shuffling" effect

            The alternation happens within a single beat, creating the
            characteristic quick footwork pattern. Each leg group gets
            half the transition time.
        """
        if self._mock_mode:
            await asyncio.sleep(hold_time)
            return

        half_time = transition_time / 2.0

        # Phase 1: Move odd legs (0, 2, 4) to target, even legs stay
        odd_target = list(target_angles)
        for leg in [1, 3, 5]:  # Even legs stay at previous position
            for j in range(3):
                odd_target[leg * 3 + j] = self._last_angles[leg * 3 + j]

        steps1 = max(5, int(half_time * 30))
        for i in range(steps1):
            t = i / (steps1 - 1) if steps1 > 1 else 1.0
            interp = [
                prev + (target - prev) * t
                for prev, target in zip(self._last_angles, odd_target)
            ]
            await asyncio.sleep(half_time / steps1)

        # Phase 2: Move even legs (1, 3, 5) to target
        # Odd legs are now at target, even legs move from previous
        even_start = list(odd_target)  # odd legs at target, even at previous
        steps2 = max(5, int(half_time * 30))
        for i in range(steps2):
            t = i / (steps2 - 1) if steps2 > 1 else 1.0
            interp = [
                start + (target - start) * t
                for start, target in zip(even_start, target_angles)
            ]
            await asyncio.sleep(half_time / steps2)

        remaining = hold_time - transition_time
        if remaining > 0:
            await asyncio.sleep(remaining)

    # ─── Intensity scaling ──────────────────────────────────────────────

    def _apply_intensity(self, angles: list[float], intensity: float) -> list[float]:
        """Scale move angles by intensity factor.

        At intensity=1.0, angles are unchanged.
        At intensity=0.5, angles are halfway between center (90°) and target.
        At intensity=0.0, all angles = 90° (standing still).

        LEARNING NOTE — Intensity scaling:
            This allows the robot to dance "softer" or "harder" without
            changing the choreography. It's useful for:
            - Matching the energy level of the music
            - Conserving battery (lower intensity = less servo movement)
            - Thermal management (reduce intensity if servos are hot)
            - Progressive difficulty (start at 0.5, build to 1.0)
        """
        if intensity >= 1.0:
            return list(angles)
        if intensity <= 0.0:
            return [90.0] * 18

        return [
            90.0 + (a - 90.0) * intensity
            for a in angles
        ]

    # ─── Live adjustment ────────────────────────────────────────────────

    def set_tempo(self, bpm: float) -> None:
        """Adjust the tempo mid-dance.

        This changes the beat interval for subsequent moves. Already-
        executing moves complete at their original timing.

        Args:
            bpm: New BPM value (must be > 0).
        """
        if bpm <= 0:
            logger.warning(f"Invalid BPM: {bpm}, ignoring")
            return

        if self._current_routine:
            self._current_routine.bpm = bpm
            logger.info(f"🕺 Tempo changed to {bpm:.0f} BPM")
        else:
            logger.info(f"🕺 Tempo set to {bpm:.0f} BPM (no active routine)")

    def set_intensity(self, intensity: float) -> None:
        """Adjust the dance intensity mid-dance.

        Args:
            intensity: 0.0 (standing still) to 1.0 (full range).
        """
        self._intensity = max(0.0, min(1.0, intensity))
        logger.info(f"🕺 Intensity set to {self._intensity:.2f}")

    def set_tempo_scale(self, scale: float) -> None:
        """Scale the tempo by a multiplier.

        Args:
            scale: Tempo multiplier. 1.0 = normal, 2.0 = double speed,
                0.5 = half speed.
        """
        self._tempo_scale = max(0.1, min(5.0, scale))
        logger.info(f"🕺 Tempo scale set to {self._tempo_scale:.2f}x")

    # ─── Event publishing ───────────────────────────────────────────────

    async def _publish_event(self, event_type: str, data: dict[str, Any]) -> None:
        """Publish a dance event.

        Args:
            event_type: Event type string (DANCE_STARTED, DANCE_MOVE, etc.)
            data: Event payload dict.
        """
        if self._event_callback:
            try:
                self._event_callback(event_type, data)
            except Exception as e:
                logger.error(f"Dance event callback error ({event_type}): {e}")

        logger.debug(f"📢 Dance event: {event_type} — {data.get('move_name', data.get('routine', ''))}")

    # ─── Status ────────────────────────────────────────────────────────

    def get_status(self) -> dict[str, Any]:
        """Get dance engine status for dashboard."""
        return {
            "running": self._running,
            "dancing": self._dancing,
            "paused": self._paused,
            "routine": self._current_routine.name if self._current_routine else None,
            "move_index": self._move_index,
            "total_moves": self._current_routine.move_count if self._current_routine else 0,
            "beat_count": self._beat_count,
            "tempo_scale": self._tempo_scale,
            "intensity": self._intensity,
            "current_bpm": (
                self._current_routine.bpm * self._tempo_scale
                if self._current_routine else 0.0
            ),
            "session_duration": round(time.time() - self._session_start_time, 1),
            "total_moves_executed": self._total_moves_executed,
            "total_dances_completed": self._total_dances_completed,
            "mock_mode": self._mock_mode,
            "safety": self._safety.get_status() if self._safety else None,
        }

    def is_dancing(self) -> bool:
        """Return True if a dance routine is currently executing."""
        return self._dancing

    def is_paused(self) -> bool:
        """Return True if the current dance is paused."""
        return self._paused


# ─── Singleton access ──────────────────────────────────────────────────────

_dance_engine_instance: DanceEngine | None = None


def get_dance_engine(
    safety_governor: Any = None,
    event_callback: Callable[[str, dict[str, Any]], None] | None = None,
    mock_mode: bool = False,
) -> DanceEngine:
    """Get or create the global dance engine singleton.

    Args:
        safety_governor: DanceSafetyGovernor instance.
        event_callback: Optional callback for dance events.
        mock_mode: If True, no actual servo commands.

    Returns:
        The global DanceEngine instance.
    """
    global _dance_engine_instance
    if _dance_engine_instance is None:
        _dance_engine_instance = DanceEngine(
            safety_governor=safety_governor,
            event_callback=event_callback,
            mock_mode=mock_mode,
        )
    return _dance_engine_instance


# ─── Convenience / smoke test ──────────────────────────────────────────────


async def _smoke_test() -> None:
    """Tiny self-test: create a simple routine and execute it in mock mode.

    Run with:  python -m dance_robot.dance.dance_engine
    """
    logger.info("Dance engine smoke test (mock mode)")

    # Create a simple test routine
    from dance_robot.dance.move_library import get_move

    moves = [
        get_move("standing", beats=2),
        get_move("sway_right", beats=2),
        get_move("sway_left", beats=2),
        get_move("bounce_up", beats=1),
        get_move("bounce_down", beats=1),
        get_move("standing", beats=2),
    ]

    routine = DanceRoutine(
        name="Smoke Test",
        moves=moves,
        bpm=120.0,
        description="Simple test routine",
        creator="smoke_test",
        difficulty=1,
    )

    engine = DanceEngine(mock_mode=True)
    await engine.start()

    logger.info(f"Executing routine: {routine.name} ({routine.total_beats} beats)")
    success = await engine.dance(routine)

    status = engine.get_status()
    logger.info(f"Dance complete: {success}")
    logger.info(f"Status: {status}")

    await engine.stop()


if __name__ == "__main__":
    asyncio.run(_smoke_test())
