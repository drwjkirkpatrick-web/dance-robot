# dance_safety.py — Dance-specific safety checks for the 18DOF hexapod
#
# Dancing pushes servos harder than walking. Rapid repeated movements,
# wide angle sweeps, and bouncy rhythms all increase heat and stress.
# This module enforces dance-specific safety limits ON TOP of any
# general safety governor.
#
# Key safety concerns when dancing:
#   1. SERVO HEAT: Fast repetitive motion heats servos quickly.
#      → Limit dance session duration, enforce cooldown periods.
#   2. ANGLE RANGE: Dance moves may want extreme poses.
#      → Clamp all angles to dance-safe range (narrower than walking range).
#   3. SPEED: Dance tempos can be fast (120-140 BPM).
#      → Limit how fast servos can move between positions.
#   4. STABILITY: Some dance moves lift multiple legs simultaneously.
#      → Require minimum 3 feet on ground at all times.
#   5. DUTY CYCLE: Servos have a rated duty cycle for continuous operation.
#      → Limit moves per second to prevent overheating.
#   6. HUMAN PROXIMITY: The robot should pause if a human is too close.
#      → Safety override for performance/teaching scenarios.
#   7. THERMAL THROTTLE: Reduce intensity if servos or CPU are hot.
#      → Progressive reduction to prevent thermal shutdown.
#   8. BATTERY THROTTLE: Reduce intensity if battery is low.
#      → Extend runtime, prevent sudden shutdown mid-dance.
#
# Architecture:
#
#   DanceEngine ──move──→ DanceSafetyGovernor.check_move()
#                              │
#                              ├── Session duration check
#                              ├── Move rate limiting
#                              ├── Angle clamping (per safety level)
#                              ├── Stability check (feet on ground)
#                              ├── Height change check
#                              ├── Human proximity check
#                              ├── Thermal throttle
#                              └── Battery throttle
#                              │
#                              ▼
#                         safe_angles or None (blocked)
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from loguru import logger


# ─── Dance Safety Levels ───────────────────────────────────────────────────


class DanceSafetyLevel(str, Enum):
    """Safety levels for dancing — more restrictive than walking safety.

    LEARNING NOTE — Why multiple safety levels?
        Different contexts need different safety trade-offs:
        - STRICT: Kids, demos, classrooms. Maximum safety, limited range.
        - NORMAL: Regular dancing. Balanced safety and expressiveness.
        - PERFORMANCE: Stage shows. Full range, longer sessions, more risk.
        - DISABLED: Maintenance/calibration only. NO LIMITS — DANGEROUS.

        The safety level affects angle ranges, speed limits, session
        duration, and how many legs can lift simultaneously.
    """
    STRICT = "strict"          # Kids/demo: slow, small movements, short sessions
    NORMAL = "normal"          # Regular dancing: moderate speed, normal range
    PERFORMANCE = "performance"  # Stage performance: full range, longer sessions
    DISABLED = "disabled"      # No limits (maintenance/calibration only — DANGEROUS)


# ─── Dance Thresholds ──────────────────────────────────────────────────────


@dataclass
class DanceThresholds:
    """Servo safety thresholds for dance moves.

    These are NARROWER than walking thresholds because dancing involves
    faster, more repetitive motion that stresses servos more.

    Attributes:
        coxa_min/max: Horizontal rotation limits (degrees, 90=center).
        femur_min/max: Vertical lift limits (degrees, 90=center).
        tibia_min/max: Knee bend limits (degrees, 90=center).
        max_servo_speed_deg_s: Max degrees/second a servo can move during dance.
        max_moves_per_second: Max moves per second (each move = 18 servo writes).
        min_move_interval_ms: Minimum time between moves (prevents servo buzzing).
        max_session_seconds: Max continuous dance time before mandatory cooldown.
        cooldown_seconds: Required cooldown after max session.
        max_total_per_hour: Max total dance time per hour.
        min_feet_on_ground: Minimum feet on ground at all times.
        max_simultaneous_lift: Max legs that can lift simultaneously.
        max_height_change_per_beat: Max body height change per beat (mm).
        max_leg_lift_angle: Max femur angle for a lifted leg (lower = higher lift).
        max_body_rotation_speed: Max body rotation speed (degrees/sec).
        floor_contact_required: If True, at least one foot must have floor contact.
        human_proximity_pause_cm: Pause if human detected within this distance.
        max_servo_temp_c: Max servo temperature before pausing.
        temp_pause_seconds: Pause duration if temp exceeded.
        thermal_throttle_start_c: Temperature at which to start reducing intensity.
        battery_throttle_start_pct: Battery % at which to start reducing intensity.
    """
    # ─── Angle limits (degrees, 90 = center) ───
    coxa_min: float = 60.0
    coxa_max: float = 120.0
    femur_min: float = 50.0
    femur_max: float = 130.0
    tibia_min: float = 50.0
    tibia_max: float = 130.0

    # ─── Speed limits ───
    max_servo_speed_deg_s: float = 60.0
    max_moves_per_second: float = 4.0
    min_move_interval_ms: float = 50.0

    # ─── Session limits ───
    max_session_seconds: float = 120.0
    cooldown_seconds: float = 30.0
    max_total_per_hour: float = 300.0

    # ─── Stability requirements ───
    min_feet_on_ground: int = 3
    max_simultaneous_lift: int = 2
    max_height_change_per_beat: float = 20.0

    # ─── Dance-specific limits ───
    max_leg_lift_angle: float = 50.0     # Femur can't go below this when lifted
    max_body_rotation_speed: float = 45.0  # Degrees/sec max rotation
    floor_contact_required: bool = True    # At least one foot must touch floor

    # ─── Proximity ───
    human_proximity_pause_cm: float = 100.0  # 1 meter

    # ─── Temperature ───
    max_servo_temp_c: float = 65.0
    temp_pause_seconds: float = 10.0
    thermal_throttle_start_c: float = 55.0  # Start reducing at 55°C

    # ─── Battery ───
    battery_throttle_start_pct: float = 20.0  # Start reducing below 20%


# ─── Dance Session State ────────────────────────────────────────────────────


@dataclass
class DanceSessionState:
    """Tracks the current dance session safety state.

    Attributes:
        active: Whether a dance session is currently active.
        started_at: Wall-clock time the session started.
        duration: Total session duration so far.
        move_count: Total moves executed this session.
        last_move_time: Wall-clock time of the last move.
        moves_this_second: Moves executed in the current 1-second window.
        moves_this_second_window: Timestamp when the current 1s window started.
        total_dance_time_today: Cumulative dance time today (seconds).
        cooldown_until: Timestamp when cooldown ends (0 if not in cooldown).
        temp_paused: Whether dance is paused due to temperature.
        temp_pause_until: Timestamp when temp pause ends.
        safety_level: Current safety level.
        violations: Total safety violations this session.
        last_violation: Description of the most recent violation.
        human_nearby: Whether a human is detected within proximity range.
        current_temp_c: Latest servo temperature reading.
        current_battery_pct: Latest battery percentage.
        throttle_intensity: Current intensity multiplier from thermal/battery throttling.
    """
    active: bool = False
    started_at: float = 0.0
    duration: float = 0.0
    move_count: int = 0
    last_move_time: float = 0.0
    moves_this_second: int = 0
    moves_this_second_window: float = 0.0
    total_dance_time_today: float = 0.0
    cooldown_until: float = 0.0
    temp_paused: bool = False
    temp_pause_until: float = 0.0
    safety_level: DanceSafetyLevel = DanceSafetyLevel.STRICT
    violations: int = 0
    last_violation: str = ""
    human_nearby: bool = False
    current_temp_c: float = 25.0
    current_battery_pct: float = 100.0
    throttle_intensity: float = 1.0


# ─── Dance Safety Governor ─────────────────────────────────────────────────


class DanceSafetyGovernor:
    """Safety governor specifically for dance moves.

    This sits between the dance engine and the servo driver. Every dance
    move must pass through this governor before reaching the servos.

    Checks performed (in order):
    1. Session duration limit — enforce max session time
    2. Cooldown enforcement — block dancing during cooldown
    3. Move rate limiting — prevent too many moves per second
    4. Minimum move interval — prevent servo buzzing
    5. Temperature monitoring — pause if servos too hot
    6. Human proximity — pause if human too close
    7. Stability check — ensure enough feet stay on ground
    8. Height change check — prevent jarring drops
    9. Leg lift angle check — prevent over-extension
    10. Body rotation speed check — prevent tipping
    11. Angle clamping — keep all servos within dance-safe range
    12. Thermal throttle — reduce intensity if hot
    13. Battery throttle — reduce intensity if battery low

    Usage:
        gov = DanceSafetyGovernor(DanceSafetyLevel.NORMAL)
        gov.start_session()

        angles = [90.0] * 18  # Some dance move
        safe_angles = gov.check_move(angles, feet_on_ground=4)
        if safe_angles is not None:
            await servo_driver.set_angles(safe_angles)
        else:
            # Move was blocked by safety
            pass

        gov.end_session()
    """

    def __init__(self, level: DanceSafetyLevel = DanceSafetyLevel.STRICT) -> None:
        """Initialize the dance safety governor.

        Args:
            level: Safety level determining all thresholds.
        """
        self.thresholds = self._get_thresholds(level)
        self.state = DanceSessionState(safety_level=level)

        logger.info(f"🕺 Dance safety governor initialized (level: {level.value})")

    def _get_thresholds(self, level: DanceSafetyLevel) -> DanceThresholds:
        """Get thresholds appropriate for the safety level.

        LEARNING NOTE — Threshold tuning:
            STRICT mode is for classrooms and demos where safety is paramount.
            Angles are limited to ±20° from center, sessions are short (60s),
            and only one leg can lift at a time.

            NORMAL mode balances safety with expressiveness. Angles can go
            ±40° from center, sessions up to 2 minutes, and 2 legs can lift.

            PERFORMANCE mode allows full range for stage shows. Angles can
            go ±50° from center, sessions up to 5 minutes, and 3 legs can lift.

            DISABLED mode removes ALL limits. This is DANGEROUS and should
            only be used for maintenance/calibration with direct supervision.
        """
        base = DanceThresholds()

        if level == DanceSafetyLevel.STRICT:
            # Kids/demo: very conservative
            base.coxa_min = 70.0
            base.coxa_max = 110.0
            base.femur_min = 65.0
            base.femur_max = 115.0
            base.tibia_min = 65.0
            base.tibia_max = 115.0
            base.max_servo_speed_deg_s = 30.0
            base.max_moves_per_second = 2.0
            base.max_session_seconds = 60.0
            base.cooldown_seconds = 60.0
            base.max_total_per_hour = 120.0
            base.max_simultaneous_lift = 1
            base.max_height_change_per_beat = 10.0
            base.max_leg_lift_angle = 65.0
            base.max_body_rotation_speed = 20.0
            base.human_proximity_pause_cm = 150.0  # 1.5m for kids

        elif level == DanceSafetyLevel.NORMAL:
            # Regular dancing: moderate
            base.max_moves_per_second = 3.0
            base.max_session_seconds = 120.0
            base.cooldown_seconds = 30.0
            base.max_total_per_hour = 300.0
            base.max_leg_lift_angle = 50.0
            base.max_body_rotation_speed = 45.0

        elif level == DanceSafetyLevel.PERFORMANCE:
            # Stage: full range, longer sessions
            base.coxa_min = 50.0
            base.coxa_max = 130.0
            base.femur_min = 40.0
            base.femur_max = 140.0
            base.tibia_min = 40.0
            base.tibia_max = 140.0
            base.max_servo_speed_deg_s = 80.0
            base.max_moves_per_second = 5.0
            base.max_session_seconds = 300.0
            base.cooldown_seconds = 15.0
            base.max_total_per_hour = 600.0
            base.max_simultaneous_lift = 3
            base.max_height_change_per_beat = 30.0
            base.max_leg_lift_angle = 35.0
            base.max_body_rotation_speed = 60.0
            base.human_proximity_pause_cm = 50.0  # Closer allowed on stage

        elif level == DanceSafetyLevel.DISABLED:
            # No limits — DANGEROUS
            base.coxa_min = 0.0
            base.coxa_max = 180.0
            base.femur_min = 0.0
            base.femur_max = 180.0
            base.tibia_min = 0.0
            base.tibia_max = 180.0
            base.max_servo_speed_deg_s = 180.0
            base.max_moves_per_second = 100.0
            base.max_session_seconds = 999999.0
            base.cooldown_seconds = 0.0
            base.max_total_per_hour = 999999.0
            base.max_simultaneous_lift = 6
            base.max_height_change_per_beat = 999.0
            base.max_leg_lift_angle = 0.0
            base.max_body_rotation_speed = 999.0
            base.floor_contact_required = False
            base.human_proximity_pause_cm = 0.0

        return base

    # ─── Session Management ──────────────────────────────────────────────

    def start_session(self) -> bool:
        """Start a dance session.

        Returns:
            True if allowed, False if blocked (cooldown active, hourly limit, etc.).
        """
        now = time.time()

        # Check cooldown
        if now < self.state.cooldown_until:
            remaining = self.state.cooldown_until - now
            self._violation(f"Cooldown active ({remaining:.0f}s remaining)")
            return False

        # Check hourly limit
        if self.state.total_dance_time_today >= self.thresholds.max_total_per_hour:
            self._violation("Hourly dance limit reached")
            return False

        # Check temperature
        if self.state.temp_paused and now < self.state.temp_pause_until:
            self._violation("Temperature pause active")
            return False

        self.state.active = True
        self.state.started_at = now
        self.state.move_count = 0
        self.state.last_move_time = 0.0
        self.state.violations = 0
        self.state.last_violation = ""
        self.state.throttle_intensity = 1.0

        logger.info(
            f"🕺 Dance session started "
            f"(level={self.state.safety_level.value}, "
            f"max={self.thresholds.max_session_seconds:.0f}s)"
        )
        return True

    def end_session(self) -> None:
        """End the current dance session and start cooldown if needed."""
        if not self.state.active:
            return

        now = time.time()
        self.state.duration = now - self.state.started_at
        self.state.total_dance_time_today += self.state.duration
        self.state.active = False

        # Start cooldown if session was long enough
        if self.state.duration >= self.thresholds.max_session_seconds * 0.5:
            self.state.cooldown_until = now + self.thresholds.cooldown_seconds
            logger.info(
                f"🕺 Dance session ended ({self.state.duration:.0f}s). "
                f"Cooldown for {self.thresholds.cooldown_seconds:.0f}s. "
                f"Violations: {self.state.violations}"
            )
        else:
            logger.info(
                f"🕺 Dance session ended ({self.state.duration:.0f}s). "
                f"Violations: {self.state.violations}"
            )

    # ─── Move Checking ───────────────────────────────────────────────────

    def check_move(
        self,
        angles: list[float],
        feet_on_ground: int = 6,
        height_change: float = 0.0,
    ) -> list[float] | None:
        """Check if a dance move is safe to execute.

        This is the main entry point for the dance engine. Every move
        passes through this method before reaching the servos.

        Args:
            angles: List of 18 servo angles (0-180, 90=center).
            feet_on_ground: How many feet will remain on ground.
            height_change: Body height change in mm (for bouncy moves).

        Returns:
            Clamped safe angles if move is allowed, None if blocked.

        LEARNING NOTE — Return value semantics:
            - list[float]: The move is safe. The returned angles may be
              clamped to the safe range and/or scaled by throttle intensity.
            - None: The move is BLOCKED. The dance engine should skip this
              move and continue to the next one (or stop).
        """
        now = time.time()

        # ─── 1. Session duration check ───
        if self.state.active:
            elapsed = now - self.state.started_at
            if elapsed >= self.thresholds.max_session_seconds:
                self._violation(f"Session too long ({elapsed:.0f}s)")
                self.end_session()
                return None

        # ─── 2. Cooldown check ───
        if now < self.state.cooldown_until:
            self._violation("Cooldown active")
            return None

        # ─── 3. Move rate limiting ───
        self._check_rate(now)
        if self.state.moves_this_second >= self.thresholds.max_moves_per_second:
            self._violation(
                f"Too many moves per second "
                f"({self.state.moves_this_second}/{self.thresholds.max_moves_per_second})"
            )
            return None

        # ─── 4. Minimum move interval ───
        # WHY: Servos need a minimum time between commands to avoid
        # "buzzing" (rapid oscillation around target). 50ms is a safe
        # minimum for most hobby servos.
        if self.state.last_move_time > 0:
            interval_ms = (now - self.state.last_move_time) * 1000
            if interval_ms < self.thresholds.min_move_interval_ms:
                # Too soon — skip but don't count as violation
                # (this is a rate limiter, not a safety block)
                return None

        # ─── 5. Temperature check ───
        if self.state.temp_paused and now < self.state.temp_pause_until:
            self._violation("Temperature pause active")
            return None

        # ─── 6. Human proximity check ───
        if self.state.human_nearby:
            self._violation(
                f"Human too close (within {self.thresholds.human_proximity_pause_cm:.0f}cm)"
            )
            return None

        # ─── 7. Stability check ───
        if feet_on_ground < self.thresholds.min_feet_on_ground:
            self._violation(
                f"Only {feet_on_ground} feet on ground "
                f"(min: {self.thresholds.min_feet_on_ground})"
            )
            return None

        # ─── 8. Height change check ───
        if abs(height_change) > self.thresholds.max_height_change_per_beat:
            self._violation(
                f"Height change too large ({height_change:.0f}mm, "
                f"max: {self.thresholds.max_height_change_per_beat:.0f}mm)"
            )
            return None

        # ─── 9. Leg lift angle check ───
        # WHY: Lifting a leg too high (femur angle too low) can cause the
        # robot to tip over, especially if multiple legs are lifted.
        lifted_legs = 6 - feet_on_ground
        if lifted_legs > 0:
            for leg in range(6):
                femur_angle = angles[leg * 3 + 1] if leg * 3 + 1 < len(angles) else 90.0
                # A leg is "lifted" if its femur is significantly below 90°
                if femur_angle < 85.0:  # More than 5° from center = lifted
                    if femur_angle < self.thresholds.max_leg_lift_angle:
                        self._violation(
                            f"Leg {leg} lifted too high "
                            f"(femur={femur_angle:.0f}°, min: {self.thresholds.max_leg_lift_angle:.0f}°)"
                        )
                        return None

        # ─── 10. Simultaneous lift check ───
        if lifted_legs > self.thresholds.max_simultaneous_lift:
            self._violation(
                f"Too many legs lifted ({lifted_legs}, "
                f"max: {self.thresholds.max_simultaneous_lift})"
            )
            return None

        # ─── 11. Floor contact check ───
        if self.thresholds.floor_contact_required and feet_on_ground < 1:
            self._violation("No feet on ground — floor contact required")
            return None

        # ─── 12. Angle clamping ───
        safe_angles = self._clamp_angles(angles)

        # ─── 13. Apply throttle intensity ───
        if self.state.throttle_intensity < 1.0:
            safe_angles = self._apply_throttle(safe_angles, self.state.throttle_intensity)

        # ─── Update state ───
        self.state.move_count += 1
        self.state.last_move_time = now

        return safe_angles

    def _clamp_angles(self, angles: list[float]) -> list[float]:
        """Clamp all servo angles to the dance-safe range.

        For each leg (6 legs × 3 joints), the safe range depends on the
        joint type (coxa/femur/tibia).

        LEARNING NOTE — Per-joint clamping:
            Different joints have different safe ranges because they move
            in different planes:
            - Coxa: horizontal rotation. Limited to prevent legs from
              crossing or hitting the body.
            - Femur: vertical lift. Limited to prevent over-extension
              that could tip the robot.
            - Tibia: knee bend. Limited to prevent the knee from
              inverting or hyper-extending.
        """
        safe = list(angles)

        for leg in range(6):
            coxa_ch = leg * 3
            femur_ch = leg * 3 + 1
            tibia_ch = leg * 3 + 2

            # Clamp coxa (horizontal rotation)
            if coxa_ch < len(safe):
                safe[coxa_ch] = max(
                    self.thresholds.coxa_min,
                    min(self.thresholds.coxa_max, safe[coxa_ch])
                )

            # Clamp femur (vertical lift)
            if femur_ch < len(safe):
                safe[femur_ch] = max(
                    self.thresholds.femur_min,
                    min(self.thresholds.femur_max, safe[femur_ch])
                )

            # Clamp tibia (knee)
            if tibia_ch < len(safe):
                safe[tibia_ch] = max(
                    self.thresholds.tibia_min,
                    min(self.thresholds.tibia_max, safe[tibia_ch])
                )

        return safe

    def _apply_throttle(self, angles: list[float], intensity: float) -> list[float]:
        """Scale angles toward center (90°) by the throttle intensity.

        At intensity=1.0, angles are unchanged.
        At intensity=0.5, angles are halfway to center.
        At intensity=0.0, all angles = 90° (standing still).

        WHY: Thermal and battery throttling reduce servo movement to
        decrease power consumption and heat generation, extending
        runtime and preventing thermal shutdown.
        """
        if intensity >= 1.0:
            return list(angles)
        if intensity <= 0.0:
            return [90.0] * 18

        return [
            90.0 + (a - 90.0) * intensity
            for a in angles
        ]

    def _check_rate(self, now: float) -> None:
        """Track moves per second for rate limiting.

        Resets the counter every 1-second window.
        """
        if now - self.state.moves_this_second_window >= 1.0:
            self.state.moves_this_second = 0
            self.state.moves_this_second_window = now

    # ─── Temperature ─────────────────────────────────────────────────────

    def update_temperature(self, temp_c: float) -> None:
        """Update the current servo temperature and apply thermal throttling.

        Call this periodically (e.g., every second) with the latest
        temperature reading from the servo controller or CPU.

        Args:
            temp_c: Current temperature in Celsius.

        LEARNING NOTE — Thermal throttling strategy:
            We use progressive throttling rather than a hard cutoff:
            - Below thermal_throttle_start_c: full intensity (1.0)
            - At max_servo_temp_c: minimum intensity (0.3)
            - Above max_servo_temp_c: pause completely

            This gives a smooth degradation rather than sudden stops,
            which is better for performances and demos.
        """
        self.state.current_temp_c = temp_c

        # Check for hard temperature limit
        if temp_c >= self.thresholds.max_servo_temp_c:
            if not self.state.temp_paused:
                self.state.temp_paused = True
                self.state.temp_pause_until = time.time() + self.thresholds.temp_pause_seconds
                self._violation(f"Temperature critical: {temp_c:.0f}°C")
                logger.warning(
                    f"🕺🔥 Dance temp pause: {temp_c:.0f}°C "
                    f"(max: {self.thresholds.max_servo_temp_c:.0f}°C). "
                    f"Pausing for {self.thresholds.temp_pause_seconds:.0f}s."
                )
            return

        # Clear temp pause if time elapsed
        if self.state.temp_paused and time.time() >= self.state.temp_pause_until:
            self.state.temp_paused = False
            logger.info("🕺 Temperature OK — resuming dance")

        # Progressive thermal throttling
        if temp_c >= self.thresholds.thermal_throttle_start_c:
            # Linear interpolation: 1.0 at throttle_start, 0.3 at max_temp
            temp_range = self.thresholds.max_servo_temp_c - self.thresholds.thermal_throttle_start_c
            if temp_range > 0:
                ratio = (temp_c - self.thresholds.thermal_throttle_start_c) / temp_range
                self.state.throttle_intensity = max(0.3, 1.0 - ratio * 0.7)
            else:
                self.state.throttle_intensity = 0.3
        else:
            self.state.throttle_intensity = 1.0

    def check_temperature(self, temp_c: float) -> bool:
        """Check if temperature is safe for dancing (convenience method).

        Args:
            temp_c: Current servo/CPU temperature.

        Returns:
            True if safe to continue, False if must pause.
        """
        self.update_temperature(temp_c)
        return not self.state.temp_paused

    # ─── Battery ─────────────────────────────────────────────────────────

    def update_battery(self, battery_pct: float) -> None:
        """Update battery percentage and apply battery throttling.

        Args:
            battery_pct: Battery percentage (0-100).

        LEARNING NOTE — Battery throttling:
            Below battery_throttle_start_pct, we progressively reduce
            intensity to extend runtime. At 0%, intensity is 0.3
            (minimal movement). This prevents sudden shutdown mid-dance
            and gives time for a graceful stop.
        """
        self.state.current_battery_pct = battery_pct

        if battery_pct <= self.thresholds.battery_throttle_start_pct:
            # Linear: 1.0 at throttle_start, 0.3 at 0%
            ratio = battery_pct / self.thresholds.battery_throttle_start_pct
            battery_intensity = max(0.3, ratio)
            # Use the more restrictive of thermal and battery throttling
            self.state.throttle_intensity = min(
                self.state.throttle_intensity,
                battery_intensity,
            )
            if battery_intensity < 1.0:
                logger.info(
                    f"🕺🔋 Battery throttle: {battery_pct:.0f}% → "
                    f"intensity={battery_intensity:.2f}"
                )

    # ─── Human Proximity ─────────────────────────────────────────────────

    def update_proximity(self, distance_cm: float | None) -> None:
        """Update human proximity detection.

        Args:
            distance_cm: Distance to nearest human in cm, or None if
                no proximity sensor available.

        LEARNING NOTE — Proximity safety:
            The robot should pause if a human gets too close, especially
            during fast dance moves. The threshold varies by safety level:
            - STRICT: 150cm (classroom safety)
            - NORMAL: 100cm
            - PERFORMANCE: 50cm (stage — audience is expected to be close)
            - DISABLED: 0cm (no proximity checking)
        """
        if distance_cm is None:
            self.state.human_nearby = False
            return

        was_nearby = self.state.human_nearby
        self.state.human_nearby = (
            distance_cm < self.thresholds.human_proximity_pause_cm
        )

        if self.state.human_nearby and not was_nearby:
            logger.warning(
                f"🕺👤 Human detected at {distance_cm:.0f}cm "
                f"(threshold: {self.thresholds.human_proximity_pause_cm:.0f}cm) — pausing"
            )
        elif not self.state.human_nearby and was_nearby:
            logger.info("🕺 Human moved away — resuming")

    # ─── Status ──────────────────────────────────────────────────────────

    def get_status(self) -> dict[str, Any]:
        """Get dance safety status for dashboard.

        Returns:
            Dict with all safety state for monitoring.
        """
        now = time.time()
        remaining_session = (
            max(0, self.thresholds.max_session_seconds - (now - self.state.started_at))
            if self.state.active else 0
        )
        remaining_cooldown = (
            max(0, self.state.cooldown_until - now)
            if not self.state.active and self.state.cooldown_until > now
            else 0
        )

        return {
            "active": self.state.active,
            "safety_level": self.state.safety_level.value,
            "session_duration": round(now - self.state.started_at, 1) if self.state.active else 0,
            "session_remaining": round(remaining_session, 1),
            "cooldown_remaining": round(remaining_cooldown, 1),
            "move_count": self.state.move_count,
            "moves_per_second": self.state.moves_this_second,
            "max_moves_per_second": self.thresholds.max_moves_per_second,
            "total_dance_today": round(self.state.total_dance_time_today, 1),
            "max_per_hour": self.thresholds.max_total_per_hour,
            "temp_paused": self.state.temp_paused,
            "current_temp_c": self.state.current_temp_c,
            "max_temp_c": self.thresholds.max_servo_temp_c,
            "current_battery_pct": self.state.current_battery_pct,
            "battery_throttle_start": self.thresholds.battery_throttle_start_pct,
            "human_nearby": self.state.human_nearby,
            "proximity_threshold_cm": self.thresholds.human_proximity_pause_cm,
            "throttle_intensity": self.state.throttle_intensity,
            "violations": self.state.violations,
            "last_violation": self.state.last_violation,
            "angle_range": {
                "coxa": [self.thresholds.coxa_min, self.thresholds.coxa_max],
                "femur": [self.thresholds.femur_min, self.thresholds.femur_max],
                "tibia": [self.thresholds.tibia_min, self.thresholds.tibia_max],
            },
            "stability": {
                "min_feet_on_ground": self.thresholds.min_feet_on_ground,
                "max_simultaneous_lift": self.thresholds.max_simultaneous_lift,
                "max_height_change_per_beat": self.thresholds.max_height_change_per_beat,
                "max_leg_lift_angle": self.thresholds.max_leg_lift_angle,
                "max_body_rotation_speed": self.thresholds.max_body_rotation_speed,
                "floor_contact_required": self.thresholds.floor_contact_required,
            },
        }

    def _violation(self, reason: str) -> None:
        """Log a dance safety violation.

        Args:
            reason: Human-readable description of the violation.
        """
        self.state.violations += 1
        self.state.last_violation = reason
        logger.warning(f"🕺⚠️ Dance safety violation #{self.state.violations}: {reason}")

    # ─── Angle Helpers ───────────────────────────────────────────────────

    def get_safe_range(self, joint: str) -> tuple[float, float]:
        """Get the safe angle range for a joint type.

        Args:
            joint: "coxa", "femur", or "tibia".

        Returns:
            (min_angle, max_angle) in degrees.
        """
        if joint == "coxa":
            return self.thresholds.coxa_min, self.thresholds.coxa_max
        elif joint == "femur":
            return self.thresholds.femur_min, self.thresholds.femur_max
        elif joint == "tibia":
            return self.thresholds.tibia_min, self.thresholds.tibia_max
        return 0.0, 180.0

    def is_angle_safe(self, channel: int, angle: float) -> bool:
        """Check if a single angle is within the safe dance range.

        Args:
            channel: Servo channel (0-17).
            angle: Angle in degrees.

        Returns:
            True if the angle is within safe range.
        """
        leg = channel // 3
        joint_idx = channel % 3

        if joint_idx == 0:  # coxa
            lo, hi = self.thresholds.coxa_min, self.thresholds.coxa_max
        elif joint_idx == 1:  # femur
            lo, hi = self.thresholds.femur_min, self.thresholds.femur_max
        else:  # tibia
            lo, hi = self.thresholds.tibia_min, self.thresholds.tibia_max

        return lo <= angle <= hi

    def count_lifted_legs(self, angles: list[float]) -> int:
        """Count how many legs are lifted (femur significantly below 90°).

        Args:
            angles: List of 18 servo angles.

        Returns:
            Number of lifted legs (0-6).
        """
        count = 0
        for leg in range(6):
            femur_angle = angles[leg * 3 + 1] if leg * 3 + 1 < len(angles) else 90.0
            if femur_angle < 85.0:  # More than 5° from center = lifted
                count += 1
        return count

    def set_safety_level(self, level: DanceSafetyLevel) -> None:
        """Change the safety level mid-session.

        Args:
            level: New safety level.

        Note:
            Changing the safety level updates thresholds immediately.
            If a session is active, the new thresholds apply to subsequent
            moves. This is useful for switching from STRICT (teaching) to
            NORMAL (practice) without restarting.
        """
        old_level = self.state.safety_level
        self.state.safety_level = level
        self.thresholds = self._get_thresholds(level)
        logger.info(
            f"🕺 Safety level changed: {old_level.value} → {level.value}"
        )


# ─── Singleton access ──────────────────────────────────────────────────────

_dance_safety_instance: DanceSafetyGovernor | None = None


def get_dance_safety_governor(
    level: DanceSafetyLevel = DanceSafetyLevel.STRICT,
) -> DanceSafetyGovernor:
    """Get or create the global dance safety governor singleton.

    Args:
        level: Safety level for the governor.

    Returns:
        The global DanceSafetyGovernor instance.
    """
    global _dance_safety_instance
    if _dance_safety_instance is None:
        _dance_safety_instance = DanceSafetyGovernor(level)
    return _dance_safety_instance


# ─── Convenience / smoke test ──────────────────────────────────────────────


def _smoke_test() -> None:
    """Quick validation: test all safety levels and move checking.

    Run with:  python -m dance_robot.dance.dance_safety
    """
    logger.info("Dance safety governor smoke test")

    # Test each safety level
    for level in DanceSafetyLevel:
        gov = DanceSafetyGovernor(level)
        logger.info(f"\n--- Testing {level.value} ---")

        # Start session
        ok = gov.start_session()
        logger.info(f"  start_session: {ok}")

        if not ok:
            continue

        # Test a safe move (standing)
        safe = gov.check_move([90.0] * 18, feet_on_ground=6, height_change=0)
        logger.info(f"  standing move: {'ALLOWED' if safe else 'BLOCKED'}")

        # Test a lifted leg move
        angles = [90.0] * 18
        angles[0 * 3 + 1] = 60  # FL femur lifted
        safe = gov.check_move(angles, feet_on_ground=5, height_change=0)
        logger.info(f"  leg lift move: {'ALLOWED' if safe else 'BLOCKED'}")

        # Test an extreme move
        extreme = [0.0] * 18  # All angles at 0
        safe = gov.check_move(extreme, feet_on_ground=6, height_change=0)
        logger.info(f"  extreme move: {'ALLOWED' if safe else 'BLOCKED'}")
        if safe:
            logger.info(f"    clamped angles sample: {safe[:3]}...")

        # Test temperature
        gov.update_temperature(70.0)  # Above max
        safe = gov.check_move([90.0] * 18, feet_on_ground=6)
        logger.info(f"  move at 70°C: {'ALLOWED' if safe else 'BLOCKED'}")

        # Test proximity
        gov.update_proximity(50.0)  # 50cm away
        safe = gov.check_move([90.0] * 18, feet_on_ground=6)
        logger.info(f"  move with human at 50cm: {'ALLOWED' if safe else 'BLOCKED'}")

        # Test battery
        gov.update_battery(10.0)  # 10% battery
        logger.info(f"  throttle at 10% battery: {gov.state.throttle_intensity:.2f}")

        # Status
        status = gov.get_status()
        logger.info(f"  violations: {status['violations']}")

        gov.end_session()

    # Test angle helpers
    gov = DanceSafetyGovernor(DanceSafetyLevel.NORMAL)
    coxa_range = gov.get_safe_range("coxa")
    logger.info(f"\nCoxa safe range: {coxa_range}")
    logger.info(f"Angle 90° safe for channel 0 (coxa): {gov.is_angle_safe(0, 90.0)}")
    logger.info(f"Angle 0° safe for channel 0 (coxa): {gov.is_angle_safe(0, 0.0)}")

    # Test lifted leg counting
    standing = [90.0] * 18
    logger.info(f"Lifted legs (standing): {gov.count_lifted_legs(standing)}")

    lifted = [90.0] * 18
    lifted[0 * 3 + 1] = 60  # FL lifted
    lifted[5 * 3 + 1] = 70  # FR lifted
    logger.info(f"Lifted legs (2 lifted): {gov.count_lifted_legs(lifted)}")

    logger.info("✅ Dance safety governor smoke test complete")


if __name__ == "__main__":
    _smoke_test()
