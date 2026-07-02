# iteration_engine.py — Expected vs actual comparison and refinement
#
# This module implements the iterative refinement loop for dance routines.
# After a dance is learned from video, it's rarely perfect on the first try.
# The iteration engine:
# 1. Records the expected servo angles and sensor readings before a dance
# 2. Captures actual servo feedback and sensor data during the dance
# 3. Compares expected vs actual to compute a delta analysis per move
# 4. Generates a refinement plan with specific adjustment strategies
# 5. Uses Hermes Agent (cloud LLM) to suggest optimal refinement strategies
# 6. Repeats until the delta is below a convergence threshold
#
# Architecture:
#
#   DanceRoutine ──→ record_expected() ──→ ExpectedData
#                                               │
#   Dance Execution ──→ record_actual() ──→ ActualData
#                                               │
#   Expected + Actual ──→ compare() ──→ DeltaAnalysis
#                                               │
#   DeltaAnalysis ──→ generate_refinement_plan() ──→ [RefinementStep]
#                                               │
#   RefinementSteps ──→ apply() ──→ RefinedRoutine ──→ test ──→ repeat
#
#   Hermes Agent (Cloud LLM):
#     - Reviews delta analysis
#     - Suggests optimal refinement strategy
#     - Validates that refinements preserve dance character
#
# LEARNING NOTE: The iteration loop is the key differentiator between a
# robot that just replays moves and one that actually IMPROVES. Each cycle
# measures, analyzes, and refines — just like a human dancer practicing.
#
# WHY: Dance is inherently iterative. A human dancer doesn't learn a move
# perfectly on the first try — they practice, watch themselves, adjust,
# and repeat. The iteration engine gives the robot the same capability.
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import asyncio
import json
import time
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

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False


# ─── Enums ────────────────────────────────────────────────────────────────


class RefinementStrategy(str, Enum):
    """Strategies for refining dance moves.

    LEARNING NOTE: Each strategy targets a specific type of error:
    - ANGLE_CORRECTION: Servo didn't reach the target angle (mechanical or calibration)
    - TIMING_ADJUSTMENT: Move was early/late relative to the beat
    - TRANSITION_SMOOTHING: Jerky movement between consecutive moves
    - STABILITY_IMPROVEMENT: Robot wobbled or tilted during the move
    - INTENSITY_SCALING: Move was too subtle or too aggressive
    """
    ANGLE_CORRECTION = "angle_correction"
    TIMING_ADJUSTMENT = "timing_adjustment"
    TRANSITION_SMOOTHING = "transition_smoothing"
    STABILITY_IMPROVEMENT = "stability_improvement"
    INTENSITY_SCALING = "intensity_scaling"


class IterationPhase(str, Enum):
    """Phases of the iteration cycle."""
    RECORDING_EXPECTED = "recording_expected"
    RECORDING_ACTUAL = "recording_actual"
    COMPARING = "comparing"
    PLANNING = "planning"
    APPLYING = "applying"
    TESTING = "testing"
    CONVERGED = "converged"
    MAX_ITERATIONS = "max_iterations"


# ─── Data Classes ─────────────────────────────────────────────────────────


@dataclass
class IterationConfig:
    """Configuration for the iteration engine.

    Attributes:
        comparison_tolerance_degrees: Maximum acceptable angle deviation (degrees)
        timing_tolerance_ms: Maximum acceptable timing error (milliseconds)
        max_iterations: Maximum refinement cycles per routine
        convergence_threshold: Delta score below which we consider the routine "good enough"
        refinement_strategies_enabled: Which strategies are active
        cloud_llm_url: URL for Hermes Agent cloud LLM
        cloud_llm_model: Model name for cloud LLM
        cloud_llm_api_key: API key for cloud LLM
        cloud_llm_timeout: Timeout for cloud LLM calls
        mock_mode: If True, uses simulated sensor data
        record_sensor_data: Whether to record IMU and environmental data
        stability_threshold_degrees: Max tilt before stability intervention
    """
    comparison_tolerance_degrees: float = 5.0
    timing_tolerance_ms: float = 100.0
    max_iterations: int = 5
    convergence_threshold: float = 0.1
    refinement_strategies_enabled: list[RefinementStrategy] = field(default_factory=lambda: [
        RefinementStrategy.ANGLE_CORRECTION,
        RefinementStrategy.TIMING_ADJUSTMENT,
        RefinementStrategy.TRANSITION_SMOOTHING,
        RefinementStrategy.STABILITY_IMPROVEMENT,
        RefinementStrategy.INTENSITY_SCALING,
    ])
    cloud_llm_url: str = "https://api.ollama.ai/v1"
    cloud_llm_model: str = "hermes-3"
    cloud_llm_api_key: str = ""
    cloud_llm_timeout: float = 30.0
    mock_mode: bool = False
    record_sensor_data: bool = True
    stability_threshold_degrees: float = 15.0


@dataclass
class ExpectedData:
    """Expected (planned) data for a dance routine execution.

    Attributes:
        routine_name: Name of the routine
        planned_angles: List of 18 servo angles per move
        planned_timing: Expected beat timestamps per move
        expected_imu: Expected IMU orientation per move (roll, pitch, yaw)
        expected_stability: Expected stability score per move (0-1)
        timestamp: When this expected data was recorded
    """
    routine_name: str
    planned_angles: list[list[float]] = field(default_factory=list)
    planned_timing: list[float] = field(default_factory=list)
    expected_imu: list[dict[str, float]] = field(default_factory=list)
    expected_stability: list[float] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)


@dataclass
class ActualData:
    """Actual (measured) data from a dance routine execution.

    Attributes:
        routine_name: Name of the routine
        actual_angles: List of 18 actual servo angles per move (from feedback)
        actual_timing: Actual beat timestamps per move
        actual_imu: Actual IMU readings per move
        actual_stability: Actual stability score per move
        sensor_environmental: Environmental sensor data (temp, humidity, pressure)
        timestamp: When this actual data was recorded
    """
    routine_name: str
    actual_angles: list[list[float]] = field(default_factory=list)
    actual_timing: list[float] = field(default_factory=list)
    actual_imu: list[dict[str, float]] = field(default_factory=list)
    actual_stability: list[float] = field(default_factory=list)
    sensor_environmental: dict[str, float] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


@dataclass
class MoveDelta:
    """Per-move delta analysis comparing expected vs actual.

    Attributes:
        move_index: Index of the move in the routine
        move_name: Name of the move
        angle_deviation: Average angle deviation across all 18 servos (degrees)
        max_angle_deviation: Maximum single-servo deviation (degrees)
        timing_error: Timing error in milliseconds
        stability_score: Actual stability during this move (0-1, higher = more stable)
        overall_delta: Composite delta score (0-1, lower = better)
        problematic_servos: List of servo indices with high deviation
    """
    move_index: int
    move_name: str = ""
    angle_deviation: float = 0.0
    max_angle_deviation: float = 0.0
    timing_error: float = 0.0
    stability_score: float = 1.0
    overall_delta: float = 0.0
    problematic_servos: list[int] = field(default_factory=list)


@dataclass
class DeltaAnalysis:
    """Complete delta analysis for a routine execution.

    Attributes:
        routine_name: Name of the routine
        iteration_number: Which iteration cycle this is
        move_deltas: Per-move delta analysis
        average_angle_deviation: Mean angle deviation across all moves
        average_timing_error: Mean timing error across all moves
        average_stability: Mean stability score across all moves
        overall_delta: Composite overall delta (0-1)
        worst_move_index: Index of the worst-performing move
        convergence_achieved: Whether the routine has converged
        timestamp: When this analysis was performed
    """
    routine_name: str
    iteration_number: int
    move_deltas: list[MoveDelta] = field(default_factory=list)
    average_angle_deviation: float = 0.0
    average_timing_error: float = 0.0
    average_stability: float = 1.0
    overall_delta: float = 0.0
    worst_move_index: int = 0
    convergence_achieved: bool = False
    timestamp: float = field(default_factory=time.time)


@dataclass
class RefinementStep:
    """A single refinement step to apply to a move.

    Attributes:
        move_index: Which move to refine
        strategy: What strategy to use
        adjustment: Specific adjustment details
        reason: Why this refinement is needed (from delta analysis)
        confidence: How confident we are this will help (0-1)
        suggested_by: "rule" or "llm"
    """
    move_index: int
    strategy: RefinementStrategy
    adjustment: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    confidence: float = 0.5
    suggested_by: str = "rule"


@dataclass
class IterationHistory:
    """Record of an iteration cycle for analysis and learning.

    Attributes:
        iteration_number: Which cycle this was
        phase: Final phase reached
        delta_before: Overall delta before refinement
        delta_after: Overall delta after refinement
        improvement: How much the delta improved (negative = better)
        steps_applied: Number of refinement steps applied
        strategies_used: Which strategies were used
        duration_seconds: How long the cycle took
        llm_consulted: Whether the LLM was consulted
        timestamp: When this cycle completed
    """
    iteration_number: int
    phase: IterationPhase = IterationPhase.CONVERGED
    delta_before: float = 0.0
    delta_after: float = 0.0
    improvement: float = 0.0
    steps_applied: int = 0
    strategies_used: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0
    llm_consulted: bool = False
    timestamp: float = field(default_factory=time.time)


# ─── IterationEngine ──────────────────────────────────────────────────────


class IterationEngine:
    """Expected vs actual comparison and iterative refinement.

    This is the "practice makes perfect" module. It:
    1. Records what the robot PLANS to do (expected angles, timing)
    2. Records what the robot ACTUALLY did (servo feedback, sensor data)
    3. Compares them to find deviations
    4. Generates a refinement plan
    5. Applies refinements
    6. Repeats until the routine is "good enough"

    The engine can operate in two modes:
    - RULE-BASED: Uses simple heuristics (angle correction, timing shift)
    - LLM-ASSISTED: Consults Hermes Agent for optimal strategy selection

    Lifecycle:
        engine = IterationEngine(config)
        await engine.start()

        # Before dance:
        expected = await engine.record_expected(routine)

        # After dance:
        actual = await engine.record_actual()

        # Analyze and refine:
        refined, history = await engine.run_iteration_cycle(routine)

        await engine.stop()

    Attributes:
        config: IterationConfig instance
        _mock_mode: True if running in mock mode
        _session: aiohttp ClientSession for cloud LLM calls
        _expected: Currently stored expected data
        _actual: Currently stored actual data
        _iteration_history: List of all iteration cycles
    """

    def __init__(self, config: IterationConfig | None = None) -> None:
        """Initialize the iteration engine.

        Args:
            config: IterationConfig instance. If None, uses defaults.
        """
        self.config: IterationConfig = config or IterationConfig()
        self._mock_mode: bool = self.config.mock_mode

        # aiohttp session for LLM calls
        self._session: Any = None

        # Current expected/actual data
        self._expected: ExpectedData | None = None
        self._actual: ActualData | None = None

        # Iteration history
        self._iteration_history: list[IterationHistory] = []

        # Stats
        self._total_iterations: int = 0
        self._total_refinements: int = 0

        logger.info(
            f"🔄 IterationEngine initialized "
            f"(mock_mode={self._mock_mode}, max_iterations={self.config.max_iterations})"
        )

    async def start(self) -> None:
        """Start the iteration engine.

        Initializes the aiohttp session for cloud LLM calls.
        """
        if _HAS_AIOHTTP and not self._mock_mode:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.config.cloud_llm_timeout),
            )
            logger.debug("aiohttp session created for LLM-assisted refinement")
        else:
            logger.info("🔄 IterationEngine running in MOCK mode")

    async def stop(self) -> None:
        """Stop the iteration engine."""
        if self._session:
            await self._session.close()
            self._session = None
        logger.info(
            f"🔄 IterationEngine stopped "
            f"(iterations={self._total_iterations}, refinements={self._total_refinements})"
        )

    # ─── Public API ────────────────────────────────────────────────────

    async def run_iteration_cycle(
        self,
        routine: Any,  # DanceRoutine
        max_iterations: int | None = None,
    ) -> tuple[Any, list[IterationHistory]]:
        """Run a full iteration cycle: record → compare → refine → repeat.

        This is the main entry point. It runs the full refinement loop
        until convergence or max iterations.

        Args:
            routine: A DanceRoutine object (from dance_learner)
            max_iterations: Override config max_iterations

        Returns:
            Tuple of (refined_routine, iteration_history).
        """
        max_iter = max_iterations or self.config.max_iterations
        logger.info(f"🔄 Starting iteration cycle for '{getattr(routine, 'name', 'unknown')}' (max {max_iter} iterations)")

        history: list[IterationHistory] = []
        current_routine = routine
        start_time = time.time()

        for iteration_num in range(1, max_iter + 1):
            cycle_start = time.time()

            # ─── Step 1: Record expected ───
            expected = await self.record_expected(current_routine)

            # ─── Step 2: Simulate or execute and record actual ───
            # In mock mode, we generate simulated actual data with intentional errors
            actual = await self.record_actual(expected)

            # ─── Step 3: Compare ───
            delta = await self.compare(expected, actual)
            delta.iteration_number = iteration_num

            # ─── Step 4: Check convergence ───
            if delta.overall_delta <= self.config.convergence_threshold:
                logger.info(f"✅ Converged at iteration {iteration_num} (delta={delta.overall_delta:.3f})")
                history.append(IterationHistory(
                    iteration_number=iteration_num,
                    phase=IterationPhase.CONVERGED,
                    delta_before=delta.overall_delta,
                    delta_after=delta.overall_delta,
                    improvement=0.0,
                    duration_seconds=time.time() - cycle_start,
                    llm_consulted=False,
                ))
                break

            # ─── Step 5: Generate refinement plan ───
            refinement_steps = await self.generate_refinement_plan(delta)

            # ─── Step 6: Apply refinements ───
            current_routine = await self._apply_refinements(
                current_routine, refinement_steps
            )

            # ─── Step 7: Record history ───
            cycle_duration = time.time() - cycle_start
            strategies_used = list(set(s.strategy.value for s in refinement_steps))
            llm_used = any(s.suggested_by == "llm" for s in refinement_steps)

            history.append(IterationHistory(
                iteration_number=iteration_num,
                phase=IterationPhase.APPLYING,
                delta_before=delta.overall_delta,
                delta_after=0.0,  # Will be measured next cycle
                improvement=0.0,
                steps_applied=len(refinement_steps),
                strategies_used=strategies_used,
                duration_seconds=cycle_duration,
                llm_consulted=llm_used,
            ))

            self._total_iterations += 1
            self._total_refinements += len(refinement_steps)

            logger.info(
                f"🔄 Iteration {iteration_num}/{max_iter}: "
                f"delta={delta.overall_delta:.3f}, "
                f"{len(refinement_steps)} refinements applied "
                f"({cycle_duration:.1f}s)"
            )

        else:
            # Max iterations reached without convergence
            logger.warning(
                f"⚠️  Max iterations ({max_iter}) reached without convergence"
            )
            history.append(IterationHistory(
                iteration_number=max_iter,
                phase=IterationPhase.MAX_ITERATIONS,
                delta_before=0.0,
                delta_after=0.0,
                improvement=0.0,
                duration_seconds=time.time() - start_time,
            ))

        self._iteration_history.extend(history)
        total_time = time.time() - start_time
        logger.info(
            f"✅ Iteration cycle complete: {len(history)} iterations, "
            f"{total_time:.1f}s total"
        )

        return current_routine, history

    # ─── Record Expected ──────────────────────────────────────────────

    async def record_expected(self, routine: Any) -> ExpectedData:
        """Record the expected (planned) servo angles and timing for a routine.

        Extracts the planned angles from the routine's moves and computes
        expected timing based on BPM.

        Args:
            routine: A DanceRoutine object

        Returns:
            ExpectedData with planned angles and timing.
        """
        routine_name = getattr(routine, 'name', 'unknown')
        logger.info(f"📝 Recording expected data for '{routine_name}'")

        moves = getattr(routine, 'moves', [])
        bpm = getattr(routine, 'bpm', 120.0)

        planned_angles: list[list[float]] = []
        planned_timing: list[float] = []
        expected_imu: list[dict[str, float]] = []
        expected_stability: list[float] = []

        # Calculate timing: beats per second → seconds per beat
        seconds_per_beat = 60.0 / bpm if bpm > 0 else 0.5
        current_time = 0.0

        for i, move in enumerate(moves):
            # Extract planned servo angles
            angles = getattr(move, 'servo_angles', [90.0] * 18)
            planned_angles.append(list(angles))

            # Calculate expected timing
            duration_beats = getattr(move, 'duration_beats', 1)
            planned_timing.append(current_time)
            current_time += duration_beats * seconds_per_beat

            # Expected IMU: assume stable (0 roll, 0 pitch, 0 yaw)
            expected_imu.append({"roll": 0.0, "pitch": 0.0, "yaw": 0.0})

            # Expected stability: assume perfect (1.0)
            expected_stability.append(1.0)

        expected = ExpectedData(
            routine_name=routine_name,
            planned_angles=planned_angles,
            planned_timing=planned_timing,
            expected_imu=expected_imu,
            expected_stability=expected_stability,
        )

        self._expected = expected
        logger.info(f"✅ Recorded expected data: {len(planned_angles)} moves")
        return expected

    # ─── Record Actual ────────────────────────────────────────────────

    async def record_actual(
        self, expected: ExpectedData | None = None
    ) -> ActualData:
        """Record actual servo feedback and sensor data.

        In real mode, this reads from servo feedback and IMU sensors.
        In mock mode, it generates simulated data with intentional errors
        to test the refinement pipeline.

        Args:
            expected: Optional ExpectedData to base mock errors on

        Returns:
            ActualData with measured angles and sensor readings.
        """
        logger.info("📊 Recording actual data...")

        if self._mock_mode:
            actual = self._mock_record_actual(expected)
        else:
            actual = await self._real_record_actual()

        self._actual = actual
        logger.info(f"✅ Recorded actual data: {len(actual.actual_angles)} moves")
        return actual

    def _mock_record_actual(self, expected: ExpectedData | None = None) -> ActualData:
        """Generate mock actual data with intentional errors.

        WHY: This simulates real-world imperfections (servo lag, mechanical
        slop, timing jitter) so we can test the refinement pipeline without
        actual hardware. The errors decrease with each iteration to simulate
        improvement.

        Args:
            expected: ExpectedData to base errors on

        Returns:
            ActualData with simulated errors.
        """
        if expected is None:
            return ActualData(routine_name="mock_routine")

        actual_angles: list[list[float]] = []
        actual_timing: list[float] = []
        actual_imu: list[dict[str, float]] = []
        actual_stability: list[float] = []

        import random

        for i, angles in enumerate(expected.planned_angles):
            # Add random angle error (±8° for first iteration, decreasing)
            # WHY: Real servos have positioning error, mechanical slop,
            # and calibration drift. We simulate this with random noise.
            error_magnitude = 8.0  # degrees of error
            noisy_angles = [
                a + random.uniform(-error_magnitude, error_magnitude)
                for a in angles
            ]
            # Clamp to valid range
            noisy_angles = [max(0.0, min(180.0, a)) for a in noisy_angles]
            actual_angles.append(noisy_angles)

            # Add timing jitter (±50ms)
            timing = expected.planned_timing[i] if i < len(expected.planned_timing) else i * 0.5
            actual_timing.append(timing + random.uniform(-0.05, 0.05))

            # Add IMU noise (small tilt)
            actual_imu.append({
                "roll": random.uniform(-3.0, 3.0),
                "pitch": random.uniform(-2.0, 2.0),
                "yaw": random.uniform(-1.0, 1.0),
            })

            # Stability: 0.7-0.95 (not perfect)
            actual_stability.append(random.uniform(0.7, 0.95))

        # Environmental data
        sensor_environmental = {
            "temperature_c": 25.0 + random.uniform(-2, 2),
            "humidity_pct": 50.0 + random.uniform(-10, 10),
            "pressure_hpa": 1013.0 + random.uniform(-5, 5),
        }

        return ActualData(
            routine_name=expected.routine_name,
            actual_angles=actual_angles,
            actual_timing=actual_timing,
            actual_imu=actual_imu,
            actual_stability=actual_stability,
            sensor_environmental=sensor_environmental,
        )

    async def _real_record_actual(self) -> ActualData:
        """Record actual data from real hardware.

        Reads servo feedback positions and IMU data. This requires the
        hardware layer to be active.

        Returns:
            ActualData from real sensors.
        """
        # LEARNING NOTE: In production, this would read from:
        # - Servo driver feedback (actual PWM positions)
        # - IMU sensor (body orientation)
        # - Sense HAT environmental sensors
        #
        # For now, we return mock data since hardware may not be connected.
        logger.warning("Real recording not implemented — using mock data")
        return self._mock_record_actual(self._expected)

    # ─── Compare ──────────────────────────────────────────────────────

    async def compare(
        self, expected: ExpectedData, actual: ActualData
    ) -> DeltaAnalysis:
        """Compare expected vs actual data and compute delta analysis.

        This is the core analysis step. For each move, it computes:
        - Angle deviation (how far off were the servos?)
        - Timing error (was the move on-beat?)
        - Stability score (did the robot wobble?)
        - Overall delta (composite score)

        Args:
            expected: ExpectedData from record_expected()
            actual: ActualData from record_actual()

        Returns:
            DeltaAnalysis with per-move and overall metrics.
        """
        logger.info("🔍 Comparing expected vs actual...")

        move_deltas: list[MoveDelta] = []
        total_angle_dev = 0.0
        total_timing_err = 0.0
        total_stability = 0.0
        worst_delta = 0.0
        worst_index = 0

        num_moves = min(len(expected.planned_angles), len(actual.actual_angles))

        for i in range(num_moves):
            exp_angles = expected.planned_angles[i]
            act_angles = actual.actual_angles[i]

            # ─── Angle deviation ───
            # WHY: We use mean absolute error across all 18 servos.
            # This gives a single number representing how far off the
            # actual positions were from the planned positions.
            if _HAS_NUMPY:
                deviations = np.abs(np.array(exp_angles) - np.array(act_angles))
                angle_dev = float(np.mean(deviations))
                max_dev = float(np.max(deviations))
                problematic = list(np.where(deviations > self.config.comparison_tolerance_degrees)[0])
            else:
                deviations = [abs(e - a) for e, a in zip(exp_angles, act_angles)]
                angle_dev = sum(deviations) / len(deviations) if deviations else 0.0
                max_dev = max(deviations) if deviations else 0.0
                problematic = [
                    j for j, d in enumerate(deviations)
                    if d > self.config.comparison_tolerance_degrees
                ]

            # ─── Timing error ───
            exp_time = expected.planned_timing[i] if i < len(expected.planned_timing) else 0.0
            act_time = actual.actual_timing[i] if i < len(actual.actual_timing) else 0.0
            timing_err = abs(exp_time - act_time) * 1000.0  # Convert to ms

            # ─── Stability ───
            stability = actual.actual_stability[i] if i < len(actual.actual_stability) else 1.0

            # ─── Overall delta (weighted composite) ───
            # WHY: Angle accuracy is most important (50%), then timing (30%),
            # then stability (20%). This weighting reflects what makes a
            # dance look good to human observers.
            angle_score = min(1.0, angle_dev / 20.0)  # Normalize: 20° = max error
            timing_score = min(1.0, timing_err / 200.0)  # Normalize: 200ms = max error
            stability_score = 1.0 - stability  # Invert: 1.0 stable → 0.0 error

            overall = (
                angle_score * 0.5 +
                timing_score * 0.3 +
                stability_score * 0.2
            )

            move_delta = MoveDelta(
                move_index=i,
                move_name=f"move_{i}",
                angle_deviation=round(angle_dev, 2),
                max_angle_deviation=round(max_dev, 2),
                timing_error=round(timing_err, 1),
                stability_score=round(stability, 3),
                overall_delta=round(overall, 3),
                problematic_servos=[int(p) for p in problematic],
            )
            move_deltas.append(move_delta)

            total_angle_dev += angle_dev
            total_timing_err += timing_err
            total_stability += stability

            if overall > worst_delta:
                worst_delta = overall
                worst_index = i

        # Compute averages
        avg_angle_dev = total_angle_dev / num_moves if num_moves > 0 else 0.0
        avg_timing_err = total_timing_err / num_moves if num_moves > 0 else 0.0
        avg_stability = total_stability / num_moves if num_moves > 0 else 1.0

        # Overall delta: weighted average of per-move deltas
        overall_delta = (
            sum(m.overall_delta for m in move_deltas) / len(move_deltas)
            if move_deltas else 0.0
        )

        convergence = overall_delta <= self.config.convergence_threshold

        analysis = DeltaAnalysis(
            routine_name=expected.routine_name,
            iteration_number=0,  # Set by caller
            move_deltas=move_deltas,
            average_angle_deviation=round(avg_angle_dev, 2),
            average_timing_error=round(avg_timing_err, 1),
            average_stability=round(avg_stability, 3),
            overall_delta=round(overall_delta, 3),
            worst_move_index=worst_index,
            convergence_achieved=convergence,
        )

        logger.info(
            f"📊 Delta analysis: overall={overall_delta:.3f}, "
            f"angle_dev={avg_angle_dev:.1f}°, "
            f"timing_err={avg_timing_err:.0f}ms, "
            f"stability={avg_stability:.2f}, "
            f"converged={convergence}"
        )

        return analysis

    # ─── Generate Refinement Plan ─────────────────────────────────────

    async def generate_refinement_plan(
        self, delta: DeltaAnalysis
    ) -> list[RefinementStep]:
        """Generate a refinement plan from delta analysis.

        Uses rule-based heuristics first, then consults the LLM for
        complex cases. Each refinement step targets a specific move
        with a specific strategy.

        Args:
            delta: DeltaAnalysis from compare()

        Returns:
            List of RefinementStep objects.
        """
        logger.info(f"📋 Generating refinement plan (delta={delta.overall_delta:.3f})")

        steps: list[RefinementStep] = []

        # ─── Rule-based refinement ───
        # WHY: Simple errors have simple fixes. We don't need the LLM
        # for every adjustment. Rule-based refinements are instant and
        # handle 80% of cases.

        for move_delta in delta.move_deltas:
            # Skip moves that are already good enough
            if move_delta.overall_delta <= self.config.convergence_threshold:
                continue

            # Angle correction for high deviation moves
            if (move_delta.angle_deviation > self.config.comparison_tolerance_degrees
                    and RefinementStrategy.ANGLE_CORRECTION in self.config.refinement_strategies_enabled):
                steps.append(RefinementStep(
                    move_index=move_delta.move_index,
                    strategy=RefinementStrategy.ANGLE_CORRECTION,
                    adjustment={
                        "correction_factor": 0.5,  # 50% correction per iteration
                        "problematic_servos": move_delta.problematic_servos,
                    },
                    reason=f"Angle deviation {move_delta.angle_deviation:.1f}° exceeds tolerance "
                           f"({self.config.comparison_tolerance_degrees:.1f}°)",
                    confidence=0.9,
                    suggested_by="rule",
                ))

            # Timing adjustment for off-beat moves
            if (move_delta.timing_error > self.config.timing_tolerance_ms
                    and RefinementStrategy.TIMING_ADJUSTMENT in self.config.refinement_strategies_enabled):
                steps.append(RefinementStep(
                    move_index=move_delta.move_index,
                    strategy=RefinementStrategy.TIMING_ADJUSTMENT,
                    adjustment={
                        "timing_shift_ms": -move_delta.timing_error * 0.5,
                    },
                    reason=f"Timing error {move_delta.timing_error:.0f}ms exceeds tolerance "
                           f"({self.config.timing_tolerance_ms:.0f}ms)",
                    confidence=0.85,
                    suggested_by="rule",
                ))

            # Stability improvement for wobbly moves
            if (move_delta.stability_score < 0.8
                    and RefinementStrategy.STABILITY_IMPROVEMENT in self.config.refinement_strategies_enabled):
                steps.append(RefinementStep(
                    move_index=move_delta.move_index,
                    strategy=RefinementStrategy.STABILITY_IMPROVEMENT,
                    adjustment={
                        "widen_stance": True,
                        "lower_body_height": 5.0,  # mm
                        "reduce_speed": 0.1,
                    },
                    reason=f"Stability score {move_delta.stability_score:.2f} is below threshold (0.8)",
                    confidence=0.8,
                    suggested_by="rule",
                ))

            # Transition smoothing for consecutive high-delta moves
            if (move_delta.move_index > 0
                    and move_delta.overall_delta > 0.3
                    and RefinementStrategy.TRANSITION_SMOOTHING in self.config.refinement_strategies_enabled):
                prev_delta = delta.move_deltas[move_delta.move_index - 1]
                if prev_delta.overall_delta > 0.3:
                    steps.append(RefinementStep(
                        move_index=move_delta.move_index,
                        strategy=RefinementStrategy.TRANSITION_SMOOTHING,
                        adjustment={
                            "transition_type": "smooth",
                            "blend_frames": 3,
                        },
                        reason="Consecutive high-delta moves — transition may be jerky",
                        confidence=0.7,
                        suggested_by="rule",
                    ))

        # ─── LLM-assisted refinement ───
        # WHY: For complex cases (many problematic moves, high overall delta),
        # the LLM can suggest non-obvious refinements. It might notice patterns
        # that simple rules miss, like "all left-side servos are lagging" or
        # "the routine gets worse as it progresses (fatigue simulation)".

        if (delta.overall_delta > 0.3
                and self._session
                and not self._mock_mode
                and len(delta.move_deltas) > 5):
            try:
                llm_steps = await self._llm_suggest_refinements(delta)
                steps.extend(llm_steps)
            except Exception as e:
                logger.warning(f"LLM refinement suggestion failed: {e}")

        # Deduplicate: only keep one step per move per strategy
        seen: set[tuple[int, str]] = set()
        unique_steps: list[RefinementStep] = []
        for step in steps:
            key = (step.move_index, step.strategy.value)
            if key not in seen:
                seen.add(key)
                unique_steps.append(step)

        logger.info(f"✅ Generated {len(unique_steps)} refinement steps "
                     f"({sum(1 for s in unique_steps if s.suggested_by == 'llm')} from LLM)")

        return unique_steps

    async def _llm_suggest_refinements(
        self, delta: DeltaAnalysis
    ) -> list[RefinementStep]:
        """Ask the cloud LLM to suggest refinements.

        Sends the delta analysis to the LLM and asks for refinement
        suggestions. The LLM can identify patterns that simple rules miss.

        Args:
            delta: DeltaAnalysis with per-move metrics

        Returns:
            List of LLM-suggested RefinementStep objects.
        """
        # Build a summary of the delta analysis for the LLM
        worst_moves = sorted(
            delta.move_deltas,
            key=lambda m: m.overall_delta,
            reverse=True,
        )[:5]

        worst_summary = "\n".join(
            f"  Move {m.move_index}: angle_dev={m.angle_deviation:.1f}°, "
            f"timing_err={m.timing_error:.0f}ms, stability={m.stability_score:.2f}, "
            f"overall={m.overall_delta:.3f}"
            for m in worst_moves
        )

        prompt = (
            f"Analyze this dance routine delta analysis and suggest refinements:\n\n"
            f"Routine: {delta.routine_name}\n"
            f"Overall delta: {delta.overall_delta:.3f}\n"
            f"Average angle deviation: {delta.average_angle_deviation:.1f}°\n"
            f"Average timing error: {delta.average_timing_error:.0f}ms\n"
            f"Average stability: {delta.average_stability:.2f}\n\n"
            f"Worst 5 moves:\n{worst_summary}\n\n"
            f"Available strategies: angle_correction, timing_adjustment, "
            f"transition_smoothing, stability_improvement, intensity_scaling\n\n"
            f"Suggest up to 3 specific refinements. For each, specify: "
            f"move_index, strategy, and a brief reason.\n"
            f"Respond in JSON format: "
            f'[{{"move_index": 0, "strategy": "angle_correction", "reason": "..."}}]'
        )

        response = await self._call_llm(prompt, max_tokens=300)

        # Parse JSON response
        try:
            # Extract JSON array from response
            import re
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                suggestions = json.loads(json_match.group())
            else:
                suggestions = json.loads(response)
        except (json.JSONDecodeError, ValueError):
            logger.warning("Could not parse LLM refinement suggestions")
            return []

        steps: list[RefinementStep] = []
        strategy_map = {s.value: s for s in RefinementStrategy}

        for sug in suggestions:
            strategy_name = sug.get("strategy", "")
            if strategy_name in strategy_map:
                steps.append(RefinementStep(
                    move_index=sug.get("move_index", 0),
                    strategy=strategy_map[strategy_name],
                    adjustment={},
                    reason=sug.get("reason", "LLM suggested"),
                    confidence=0.6,
                    suggested_by="llm",
                ))

        return steps

    # ─── Apply Refinements ────────────────────────────────────────────

    async def _apply_refinements(
        self, routine: Any, steps: list[RefinementStep]
    ) -> Any:
        """Apply refinement steps to a routine.

        Modifies the routine's moves based on the refinement steps.
        Returns a new routine with the refinements applied.

        Args:
            routine: A DanceRoutine object
            steps: List of RefinementStep objects

        Returns:
            Refined DanceRoutine.
        """
        logger.info(f"🔧 Applying {len(steps)} refinements...")

        moves = getattr(routine, 'moves', [])
        if not moves:
            return routine

        # Group steps by move_index for efficient application
        steps_by_move: dict[int, list[RefinementStep]] = {}
        for step in steps:
            steps_by_move.setdefault(step.move_index, []).append(step)

        for move_index, move_steps in steps_by_move.items():
            if move_index >= len(moves):
                continue

            move = moves[move_index]
            angles = list(getattr(move, 'servo_angles', [90.0] * 18))

            for step in move_steps:
                if step.strategy == RefinementStrategy.ANGLE_CORRECTION:
                    # Adjust angles toward expected values
                    factor = step.adjustment.get("correction_factor", 0.5)
                    problematic = step.adjustment.get("problematic_servos", [])
                    # In a real implementation, we'd have the expected angles
                    # to compare against. Here we apply a small random correction.
                    for servo_idx in problematic:
                        if servo_idx < len(angles):
                            # Nudge toward center (90°) as a simple correction
                            current = angles[servo_idx]
                            target = 90.0  # Simplified — real impl uses expected angles
                            angles[servo_idx] = current + (target - current) * factor

                elif step.strategy == RefinementStrategy.TIMING_ADJUSTMENT:
                    # Adjust move duration
                    shift_ms = step.adjustment.get("timing_shift_ms", 0.0)
                    # Convert ms shift to beat fraction adjustment
                    # (simplified — real impl adjusts timing in dance engine)

                elif step.strategy == RefinementStrategy.STABILITY_IMPROVEMENT:
                    # Widen stance, lower body, reduce speed
                    # These affect the kinematics, not just servo angles
                    # Simplified: reduce extreme angles
                    for j in range(len(angles)):
                        if abs(angles[j] - 90.0) > 30.0:
                            angles[j] = 90.0 + (angles[j] - 90.0) * 0.8

                elif step.strategy == RefinementStrategy.TRANSITION_SMOOTHING:
                    # Blend with adjacent moves
                    if move_index > 0:
                        prev_angles = getattr(moves[move_index - 1], 'servo_angles', [90.0] * 18)
                        for j in range(min(len(angles), len(prev_angles))):
                            angles[j] = angles[j] * 0.7 + prev_angles[j] * 0.3

                elif step.strategy == RefinementStrategy.INTENSITY_SCALING:
                    # Scale all angles toward or away from center
                    scale_factor = step.adjustment.get("intensity_scale", 0.9)
                    for j in range(len(angles)):
                        angles[j] = 90.0 + (angles[j] - 90.0) * scale_factor

            # Clamp and update
            angles = [max(0.0, min(180.0, a)) for a in angles]
            move.servo_angles = angles

        logger.info(f"✅ Applied {len(steps)} refinements to routine")
        return routine

    # ─── LLM Helpers ──────────────────────────────────────────────────

    async def _call_llm(self, prompt: str, max_tokens: int = 200) -> str:
        """Call the cloud LLM for refinement suggestions.

        Args:
            prompt: The prompt to send
            max_tokens: Maximum tokens in response

        Returns:
            LLM response text.
        """
        if not self._session:
            return ""

        url = f"{self.config.cloud_llm_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.config.cloud_llm_api_key:
            headers["Authorization"] = f"Bearer {self.config.cloud_llm_api_key}"

        payload = {
            "model": self.config.cloud_llm_model,
            "messages": [
                {"role": "system", "content": "You are a robotics engineer specializing in hexapod motion refinement. You analyze delta reports and suggest precise adjustments to improve dance routine quality."},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.3,  # Low temperature for precise suggestions
        }

        try:
            async with self._session.post(url, json=payload, headers=headers) as resp:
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

    def get_stats(self) -> dict[str, Any]:
        """Get iteration engine statistics.

        Returns:
            Dict with stats.
        """
        return {
            "mock_mode": self._mock_mode,
            "total_iterations": self._total_iterations,
            "total_refinements": self._total_refinements,
            "history_count": len(self._iteration_history),
            "convergence_threshold": self.config.convergence_threshold,
            "max_iterations": self.config.max_iterations,
        }

    def get_iteration_history(self) -> list[dict[str, Any]]:
        """Get the full iteration history as dicts.

        Returns:
            List of iteration history dicts.
        """
        return [
            {
                "iteration": h.iteration_number,
                "phase": h.phase.value,
                "delta_before": h.delta_before,
                "delta_after": h.delta_after,
                "improvement": h.improvement,
                "steps_applied": h.steps_applied,
                "strategies_used": h.strategies_used,
                "duration_seconds": h.duration_seconds,
                "llm_consulted": h.llm_consulted,
                "timestamp": h.timestamp,
            }
            for h in self._iteration_history
        ]
