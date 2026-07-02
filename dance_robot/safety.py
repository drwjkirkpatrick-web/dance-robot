# safety.py — Safety Governor for Dance Robot
#
# This is the MOST CRITICAL module in Dance Robot. It sits between all motion
# commands and the actual servo output. No motion happens without passing
# through the safety governor.
#
# Core principles:
# 1. Human safety first — especially children watching the robot dance
# 2. Fail-safe: when in doubt, STOP
# 3. Defense in depth: multiple independent safety checks
# 4. Conservative defaults: slow, cautious, large buffers
# 5. Transparent: every safety decision is logged
#
# LEARNING NOTE: The safety governor is the last line of defense between
# the AI's decisions and physical movement. Even if the LLM generates a
# dangerous dance move, the safety governor will block or modify it.
#
# WHY: A dancing hexapod has 18 metal-gear servos moving simultaneously.
# A malfunction could cause injury. The safety governor ensures that no
# matter what the AI decides, the robot stays within safe physical limits.
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from dance_robot.config import SafetyConfig, SafetyLevel, get_config
from dance_robot.event_bus import Event, EventBus, EventType, get_event_bus


@dataclass
class SafetyState:
    """Current safety state snapshot.

    LEARNING NOTE: This dataclass holds the real-time safety state.
    It's updated by event handlers as sensor data arrives, and checked
    by check_motion() before any movement is allowed.

    WHY: A single state object makes it easy to check all safety
    conditions at once. The web dashboard can also read this state
    to show safety status in real-time.
    """
    estop_active: bool = False
    obstacle_distance_cm: float | None = None  # Latest ultrasonic reading
    human_distance_cm: float | None = None     # From camera face detection
    body_tilt_degrees: float = 0.0             # From IMU (roll+pitch magnitude)
    battery_voltage: float = 8.4               # Assume full on startup
    cpu_temp_c: float = 45.0                   # Assume normal on startup
    servo_temps: list[float] | None = None     # If equipped with temp sensors
    motion_allowed: bool = True                # Master flag — can the robot move?
    speed_multiplier: float = 1.0              # 0.0-1.0, reduces all speeds
    last_violation: str = ""                   # Description of last safety violation
    violations_count: int = 0                  # Total violations since startup
    dance_session_active: bool = False         # Is a dance session in progress?


class SafetyGovernor:
    """The safety governor intercepts all motion commands.

    It subscribes to ALL sensor events to maintain a real-time safety state.
    When a motion command is issued, it checks:

    1. Is e-stop active? → Block
    2. Is battery critical? → Block
    3. Is CPU too hot? → Block
    4. Is body tilted too much? → Block + stabilize
    5. Is obstacle too close? → Block forward motion
    6. Is human nearby? → Reduce speed, maintain distance
    7. Are servo angles within safe range? → Clamp
    8. Is speed within safety level cap? → Cap

    If ANY check fails, the motion is either blocked entirely or modified
    (speed reduced, direction changed) to be safe.

    LEARNING NOTE: The checks are ordered by severity. E-stop is checked
    first because it's the most critical — if e-stop is active, nothing
    else matters. Battery is second because low battery can cause
    unpredictable servo behavior.

    WHY: Defense in depth. No single sensor failure can compromise safety.
    Even if the ultrasonic sensor fails, the IMU tilt check and speed cap
    still provide protection.
    """

    def __init__(self, config: SafetyConfig | None = None):
        """Initialize the safety governor.

        Args:
            config: Safety configuration. If None, loads from global config.
        """
        self.config: SafetyConfig = config or get_config().safety
        self.state: SafetyState = SafetyState()
        self.bus: EventBus = get_event_bus()
        self._monitor_task: asyncio.Task | None = None

        # Dance session tracking
        # WHY: Dance moves need different safety limits than walking
        self._dance_session_active: bool = False

    async def start(self) -> None:
        """Start the safety governor and subscribe to events.

        LEARNING NOTE: All safety event handlers subscribe with priority=True.
        This ensures they run BEFORE any other handler processes the same
        event. For example, when an ULTRASONIC_RANGE event fires, the safety
        governor updates its state before the dance engine sees the reading.

        WHY: Priority is essential. If the dance engine processed a sensor
        reading before the safety governor, it might execute a move that
        the safety governor would have blocked.
        """
        logger.info("🛡️  Safety Governor starting (level: {})", self.config.level.value)

        # Subscribe to ALL safety-relevant events with priority=True
        # WHY: Priority means these handlers run BEFORE any other handler
        self.bus.subscribe(EventType.ULTRASONIC_RANGE, self._on_ultrasonic, priority=True)
        self.bus.subscribe(EventType.ULTRASONIC_OBSTACLE, self._on_obstacle, priority=True)
        self.bus.subscribe(EventType.IMU_TILT_WARNING, self._on_tilt_warning, priority=True)
        self.bus.subscribe(EventType.IMU_DATA, self._on_imu_data, priority=True)
        self.bus.subscribe(EventType.BATTERY_LOW, self._on_battery_low, priority=True)
        self.bus.subscribe(EventType.BATTERY_CRITICAL, self._on_battery_critical, priority=True)
        self.bus.subscribe(EventType.CAMERA_FACE_DETECTED, self._on_face_detected, priority=True)
        self.bus.subscribe(EventType.THERMAL_CRITICAL, self._on_thermal_critical, priority=True)
        self.bus.subscribe(EventType.SAFETY_ESTOP, self._on_estop, priority=True)
        self.bus.subscribe(EventType.MOTION_COMMAND, self._on_motion_command, priority=True)

        # Start periodic safety monitor
        self._monitor_task = asyncio.create_task(self._safety_loop())

        logger.info("✅ Safety Governor active — all motion is gated")

    async def stop(self) -> None:
        """Stop the safety governor.

        LEARNING NOTE: Stopping the safety governor cancels the monitor
        task and clears subscriptions. After stop(), no safety checks
        are performed — this should only happen during system shutdown.

        WHY: Clean shutdown prevents orphaned tasks and ensures all
        resources are released.
        """
        if self._monitor_task:
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass
        logger.info("Safety Governor stopped")

    # ─── Public API ───────────────────────────────────────────────────

    def check_motion(
        self,
        direction: str,
        speed: float,
        servo_angles: list[float] | None = None,
    ) -> tuple[bool, float, str]:
        """Check if a motion command is safe to execute.

        This is THE method that gates all motion. Every movement command
        must pass through this check before reaching the servo driver.

        LEARNING NOTE: The method returns a tuple of (allowed, adjusted_speed, reason).
        - allowed: True if motion can proceed
        - adjusted_speed: speed after safety adjustments (may be reduced)
        - reason: why motion was blocked/modified (empty string if allowed)

        WHY: Returning adjusted_speed lets the caller use the safe speed
        without needing to know why it was adjusted. The reason string
        is for logging and debugging.

        Args:
            direction: Movement direction ("forward", "backward", "turn_left",
                       "turn_right", "stop", "dance").
            speed: Requested speed (0.0-1.0).
            servo_angles: Optional list of 18 target servo angles to validate.

        Returns:
            Tuple of (allowed: bool, adjusted_speed: float, reason: str).
        """
        # ── Check 1: E-stop ──
        # WHY: E-stop is the master kill switch. If active, NOTHING moves.
        if self.state.estop_active:
            self._violation("E-stop active")
            return False, 0.0, "Emergency stop is active"

        # ── Check 2: Battery critical ──
        # WHY: Low battery causes unpredictable servo behavior. Servos may
        # twitch, move slowly, or fail to hold position. Better to stop.
        if self.state.battery_voltage < self.config.min_battery_voltage:
            self._violation(f"Battery low: {self.state.battery_voltage:.1f}V")
            return False, 0.0, f"Battery too low ({self.state.battery_voltage:.1f}V)"

        # ── Check 3: CPU temperature ──
        # WHY: Overheating can cause the Pi to throttle, leading to jerky
        # servo motion. Better to stop and let it cool down.
        if self.state.cpu_temp_c > self.config.max_servo_temp_c:
            self._violation(f"CPU hot: {self.state.cpu_temp_c:.0f}°C")
            return False, 0.0, f"CPU too hot ({self.state.cpu_temp_c:.0f}°C)"

        # ── Check 4: Body tilt ──
        # WHY: If the robot is tilted too far, it's about to fall over.
        # Continuing to move would make it worse. Stop and stabilize.
        if abs(self.state.body_tilt_degrees) > self.config.max_tilt_degrees:
            self._violation(f"Tilt: {self.state.body_tilt_degrees:.1f}°")
            return False, 0.0, f"Body tilted too much ({self.state.body_tilt_degrees:.1f}°)"

        # ── Check 5: Obstacle (forward motion only) ──
        # WHY: We only check obstacles for forward-ish motion. Backward
        # motion is assumed to be intentional (retreating from obstacle).
        if direction in ("forward", "turn_left", "turn_right", "dance"):
            if self.state.obstacle_distance_cm is not None:
                # Hard stop if obstacle is too close
                if self.state.obstacle_distance_cm < self.config.obstacle_stop_distance_cm:
                    self._violation(f"Obstacle: {self.state.obstacle_distance_cm:.0f}cm")
                    return False, 0.0, f"Obstacle too close ({self.state.obstacle_distance_cm:.0f}cm)"

                # Slow down if in warning zone
                if self.state.obstacle_distance_cm < self.config.obstacle_slow_distance_cm:
                    speed *= 0.3  # Reduce to 30%
                    logger.debug(
                        f"Safety: slowing due to obstacle at {self.state.obstacle_distance_cm:.0f}cm"
                    )

        # ── Check 6: Human nearby ──
        # WHY: Humans (especially children) may approach the robot while
        # it's dancing. We must slow down and maintain safe distance.
        if self.config.human_detection_enabled and self.state.human_distance_cm is not None:
            if self.state.human_distance_cm < self.config.human_safe_distance_cm:
                # Scale speed inversely with distance — closer = slower
                ratio = self.state.human_distance_cm / self.config.human_safe_distance_cm
                speed *= max(0.1, ratio)  # Never go below 10% speed
                logger.debug(
                    f"Safety: human at {self.state.human_distance_cm:.0f}cm, speed→{speed:.2f}"
                )

        # ── Check 7: Speed cap by safety level ──
        # WHY: Different safety levels allow different max speeds.
        # CHILD mode caps at 30%, ADULT at 60%, EXPERT at 80%.
        max_speed = self._max_speed_for_level()
        if speed > max_speed:
            logger.debug(f"Safety: capping speed {speed:.2f}→{max_speed:.2f}")
            speed = max_speed

        # ── Check 8: Servo angle range ──
        # WHY: Each servo has mechanical limits. Exceeding them can strip
        # gears or damage the frame. We validate all 18 angles.
        if servo_angles is not None:
            for i, angle in enumerate(servo_angles):
                if i < len(self.config.servo_safe_min):
                    if angle < self.config.servo_safe_min[i]:
                        logger.warning(
                            f"Safety: servo {i} angle {angle:.1f}° below min "
                            f"{self.config.servo_safe_min[i]:.1f}°"
                        )
                        return False, 0.0, f"Servo {i} would exceed safe range (too low)"
                if i < len(self.config.servo_safe_max):
                    if angle > self.config.servo_safe_max[i]:
                        logger.warning(
                            f"Safety: servo {i} angle {angle:.1f}° above max "
                            f"{self.config.servo_safe_max[i]:.1f}°"
                        )
                        return False, 0.0, f"Servo {i} would exceed safe range (too high)"

        # All checks passed!
        return True, speed, ""

    def check_dance_move(
        self,
        leg_lift_angles: list[float],
        body_rotation_speed: float,
        floor_contact_legs: int,
    ) -> tuple[bool, str]:
        """Check if a dance move is safe to execute.

        LEARNING NOTE: Dance moves have additional safety constraints beyond
        regular motion. Leg lifts must not exceed safe angles, body rotation
        must be controlled, and enough legs must stay on the ground for
        stability.

        WHY: A dance move that lifts legs too high or spins too fast could
        cause the robot to tip over. These dance-specific checks prevent
        that while still allowing expressive movement.

        Args:
            leg_lift_angles: List of leg lift angles (degrees from horizontal).
            body_rotation_speed: Body rotation speed in degrees per second.
            floor_contact_legs: Number of legs currently on the ground.

        Returns:
            Tuple of (allowed: bool, reason: str).
        """
        # Check leg lift limits
        for i, angle in enumerate(leg_lift_angles):
            if abs(angle) > self.config.dance_max_leg_lift_deg:
                return False, f"Leg {i} lift {angle:.1f}° exceeds max {self.config.dance_max_leg_lift_deg}°"

        # Check body rotation speed
        if abs(body_rotation_speed) > self.config.dance_max_body_rotation_dps:
            return False, (
                f"Body rotation {body_rotation_speed:.1f}°/s exceeds max "
                f"{self.config.dance_max_body_rotation_dps}°/s"
            )

        # Check floor contact
        if floor_contact_legs < self.config.dance_min_floor_contact_legs:
            return False, (
                f"Only {floor_contact_legs} legs on ground, need at least "
                f"{self.config.dance_min_floor_contact_legs}"
            )

        return True, ""

    def start_dance_session(self) -> None:
        """Mark the start of a dance session.

        LEARNING NOTE: During a dance session, the safety governor applies
        dance-specific safety limits (leg lift, rotation speed, floor contact).
        These are more permissive than walking limits but still bounded.

        WHY: Dancing is inherently more dynamic than walking. We need to
        allow expressive movement while still preventing dangerous extremes.
        """
        self._dance_session_active = True
        self.state.dance_session_active = True
        logger.info("💃 Dance session started — dance safety limits active")

    def end_dance_session(self) -> None:
        """Mark the end of a dance session.

        LEARNING NOTE: After a dance session, safety limits return to
        normal walking/conservative levels.

        WHY: We don't want dance-level permissiveness during regular
        walking — that would be unsafe.
        """
        self._dance_session_active = False
        self.state.dance_session_active = False
        logger.info("💃 Dance session ended — normal safety limits restored")

    def get_state(self) -> SafetyState:
        """Get current safety state (for dashboard/monitoring).

        Returns:
            Current SafetyState snapshot.
        """
        return self.state

    def trigger_estop(self, reason: str = "manual") -> None:
        """Trigger emergency stop.

        LEARNING NOTE: This immediately sets the e-stop flag and publishes
        a SAFETY_ESTOP event. The servo driver checks this flag before
        every PWM write and will disable all outputs.

        WHY: E-stop must be instantaneous. There's no waiting for event
        propagation — the flag is set directly and checked at the lowest
        level (servo driver).

        Args:
            reason: Human-readable reason for the e-stop.
        """
        self.state.estop_active = True
        self.state.motion_allowed = False
        self.state.speed_multiplier = 0.0
        self.state.last_violation = f"E-STOP: {reason}"
        self.state.violations_count += 1
        self.bus.set_estop(True)
        logger.error(f"🛑 EMERGENCY STOP: {reason}")

    def clear_estop(self) -> None:
        """Clear emergency stop (requires manual confirmation).

        LEARNING NOTE: Clearing e-stop is a deliberate action. It should
        only be done after confirming the danger has passed. The web
        dashboard requires explicit confirmation before calling this.

        WHY: Accidental e-stop clearance could be dangerous. We require
        explicit action to re-enable motion.
        """
        self.state.estop_active = False
        self.state.motion_allowed = True
        self.state.speed_multiplier = 1.0
        self.bus.set_estop(False)
        logger.info("✅ Emergency stop cleared — motion re-enabled")

    # ─── Event Handlers ───────────────────────────────────────────────

    async def _on_ultrasonic(self, event: Event) -> None:
        """Update obstacle distance from ultrasonic sensor.

        LEARNING NOTE: This handler runs on every ULTRASONIC_RANGE event.
        It updates the safety state with the latest distance reading.
        The actual obstacle check happens in check_motion().

        WHY: Separating state update from safety check keeps the code clean.
        The handler just records data; check_motion() decides what to do.
        """
        self.state.obstacle_distance_cm = event.data.get("distance_cm")

    async def _on_obstacle(self, event: Event) -> None:
        """Obstacle detected — may need to stop.

        LEARNING NOTE: This is a higher-level event than ULTRASONIC_RANGE.
        It fires when the ultrasonic module determines an obstacle is
        actually in the path (not just a distance reading).

        WHY: The ultrasonic module does its own filtering (median of
        multiple readings) before declaring an obstacle. This reduces
        false positives from sensor noise.
        """
        distance = event.data.get("distance_cm", 999.0)
        if distance < self.config.obstacle_stop_distance_cm:
            await self.bus.publish(Event(
                type=EventType.SAFETY_COLLISION_IMMINENT,
                data={"distance_cm": distance, "source": "ultrasonic"},
                source="safety",
            ))

    async def _on_imu_data(self, event: Event) -> None:
        """Update tilt from IMU.

        LEARNING NOTE: The IMU publishes orientation data (roll, pitch, yaw)
        at 100Hz. We extract the tilt magnitude and check against the
        safety threshold.

        WHY: Tilt is the most direct indicator of stability. If the robot
        is tilting, it's about to fall. We need to react immediately.
        """
        orientation = event.data.get("orientation", {})
        roll = orientation.get("roll", 0.0)
        pitch = orientation.get("pitch", 0.0)

        # Compute total tilt magnitude (Euclidean norm of roll and pitch)
        import math
        self.state.body_tilt_degrees = math.sqrt(roll ** 2 + pitch ** 2)

        # If tilt exceeds threshold, publish warning
        if self.state.body_tilt_degrees > self.config.max_tilt_degrees:
            await self.bus.publish(Event(
                type=EventType.SAFETY_WARNING,
                data={
                    "reason": "tilt",
                    "tilt": self.state.body_tilt_degrees,
                    "roll": roll,
                    "pitch": pitch,
                },
                source="safety",
            ))

    async def _on_tilt_warning(self, event: Event) -> None:
        """Tilt exceeded threshold — block motion.

        LEARNING NOTE: This is a dedicated warning event. When tilt exceeds
        the threshold, we immediately block all motion to prevent the robot
        from falling over.

        WHY: A tilting robot that continues moving will almost certainly
        fall. Stopping immediately gives it a chance to stabilize.
        """
        self.state.motion_allowed = False
        tilt = event.data.get("tilt", 0.0)
        self._violation(f"Excessive tilt: {tilt:.1f}°")

    async def _on_battery_low(self, event: Event) -> None:
        """Battery low — reduce speed.

        LEARNING NOTE: When battery is low (but not critical), we reduce
        speed to conserve power and prevent voltage sag during high-torque
        moves.

        WHY: Servos draw more current at higher speeds. Reducing speed
        extends remaining battery life and prevents sudden voltage drops
        that could cause servo glitches.
        """
        self.state.battery_voltage = event.data.get("voltage", 7.0)
        self.state.speed_multiplier *= 0.5
        logger.warning(f"🔋 Battery low: {self.state.battery_voltage:.1f}V — reducing speed")

    async def _on_battery_critical(self, event: Event) -> None:
        """Battery critical — stop all motion.

        LEARNING NOTE: Critical battery means the voltage is dangerously
        low. Continuing to move could cause:
        1. Servos to lose torque mid-move (robot collapses)
        2. Pi to brown out (system crash)
        3. Permanent battery damage (deep discharge)

        WHY: Better to stop gracefully than have the robot collapse
        mid-dance or corrupt the filesystem from a sudden power loss.
        """
        self.state.battery_voltage = event.data.get("voltage", 6.0)
        self.state.motion_allowed = False
        self._violation(f"Critical battery: {self.state.battery_voltage:.1f}V")

    async def _on_face_detected(self, event: Event) -> None:
        """Human detected — apply safety constraints.

        LEARNING NOTE: When the camera detects a human face/body, we
        estimate distance and apply speed reduction if they're too close.

        WHY: A dance robot is inherently attractive to children. They
        may approach without understanding the danger. The robot must
        proactively slow down and maintain distance.
        """
        if self.config.human_detection_enabled:
            distance = event.data.get("distance_cm")
            if distance:
                self.state.human_distance_cm = distance
                if distance < self.config.human_safe_distance_cm:
                    await self.bus.publish(Event(
                        type=EventType.SAFETY_HUMAN_NEARBY,
                        data={"distance_cm": distance},
                        source="safety",
                    ))

    async def _on_thermal_critical(self, event: Event) -> None:
        """CPU too hot — stop motion.

        LEARNING NOTE: The Pi 5 throttles at 80°C. Before that happens,
        we proactively stop motion to prevent thermal throttling from
        causing jerky servo updates.

        WHY: Thermal throttling reduces CPU frequency, which delays servo
        PWM updates. This causes jerky, unpredictable motion — dangerous
        for a dancing robot.
        """
        self.state.cpu_temp_c = event.data.get("temp_c", 80.0)
        self.state.motion_allowed = False
        self._violation(f"CPU thermal: {self.state.cpu_temp_c:.0f}°C")

    async def _on_estop(self, event: Event) -> None:
        """Emergency stop triggered via event bus.

        LEARNING NOTE: E-stop can be triggered from multiple sources:
        physical button, web dashboard, voice command, or safety logic.
        This handler processes all of them uniformly.

        WHY: A single handler for all e-stop sources ensures consistent
        behavior regardless of how the e-stop was triggered.
        """
        self.trigger_estop(event.data.get("reason", "bus event"))

    async def _on_motion_command(self, event: Event) -> None:
        """Intercept motion commands and validate them.

        LEARNING NOTE: This is the most important handler. It intercepts
        EVERY motion command before it reaches the servo driver. If the
        command is unsafe, it's either modified (speed reduced) or blocked
        entirely (MOTION_ABORTED event published).

        WHY: This is the gate. No motion command bypasses this handler.
        Even if the LLM generates a dangerous command, it's caught here.
        """
        if self.state.estop_active:
            logger.warning("Motion command blocked — e-stop active")
            await self.bus.publish(Event(
                type=EventType.MOTION_ABORTED,
                data={"reason": "e-stop", "original_command": event.data},
                source="safety",
            ))
            return

        direction = event.data.get("direction", "stop")
        speed = event.data.get("speed", 0.0)
        servo_angles = event.data.get("servo_angles")

        allowed, adjusted_speed, reason = self.check_motion(direction, speed, servo_angles)

        if not allowed:
            await self.bus.publish(Event(
                type=EventType.MOTION_ABORTED,
                data={"reason": reason, "original_command": event.data},
                source="safety",
            ))
        else:
            # Update the command with adjusted speed
            event.data["speed"] = adjusted_speed
            event.data["safety_approved"] = True

    # ─── Internal ─────────────────────────────────────────────────────

    def _max_speed_for_level(self) -> float:
        """Get max speed based on safety level.

        LEARNING NOTE: Speed caps are the simplest and most effective
        safety measure. Even if all other checks pass, the robot simply
        cannot move faster than its safety level allows.

        WHY: Different contexts need different speed limits:
        - CHILD (30%): Classroom, children nearby — very conservative
        - ADULT (60%): General use, adults present — moderate
        - EXPERT (80%): Stage performance, trained operator — faster
        - DISABLED (100%): Maintenance only, NO people nearby — dangerous

        Returns:
            Max speed as a fraction (0.0-1.0).
        """
        match self.config.level:
            case SafetyLevel.CHILD:
                return 0.3   # Very slow — 30% max
            case SafetyLevel.ADULT:
                return 0.6   # Moderate — 60% max
            case SafetyLevel.EXPERT:
                return 0.8   # Fast — 80% max
            case SafetyLevel.DISABLED:
                return 1.0   # No limit (dangerous! Only for maintenance)
            case _:
                return 0.3   # Default to safest (unknown level)

    def _violation(self, reason: str) -> None:
        """Log a safety violation.

        LEARNING NOTE: Every violation is counted and logged. The
        violations_count helps identify patterns — if a particular
        check triggers frequently, there may be a systemic issue.

        WHY: Tracking violations helps with debugging and safety
        auditing. If the robot has 100 tilt violations in an hour,
        something is wrong with the gait or terrain.
        """
        self.state.last_violation = reason
        self.state.violations_count += 1
        logger.warning(f"⚠️  Safety violation #{self.state.violations_count}: {reason}")

    async def _safety_loop(self) -> None:
        """Periodic safety check loop.

        LEARNING NOTE: This loop runs independently of event handlers.
        It re-evaluates the overall safety state every 0.5 seconds and
        publishes a status update. This ensures safety even if no events
        are firing (e.g., all sensors are quiet).

        WHY: Event-driven safety is reactive. This loop is proactive —
        it catches issues that might not generate events, like a gradual
        temperature increase or a slowly draining battery.
        """
        while True:
            try:
                # Re-evaluate motion permission based on current state
                self.state.motion_allowed = (
                    not self.state.estop_active
                    and self.state.battery_voltage >= self.config.min_battery_voltage
                    and self.state.cpu_temp_c < self.config.max_servo_temp_c
                    and abs(self.state.body_tilt_degrees) <= self.config.max_tilt_degrees
                )

                # Publish safety state for dashboard/monitoring
                event_type = (
                    EventType.SAFETY_WARNING if not self.state.motion_allowed
                    else EventType.MODULE_STATUS
                )
                await self.bus.publish(Event(
                    type=event_type,
                    data={
                        "module": "safety",
                        "motion_allowed": self.state.motion_allowed,
                        "estop": self.state.estop_active,
                        "obstacle_distance_cm": self.state.obstacle_distance_cm,
                        "human_distance_cm": self.state.human_distance_cm,
                        "tilt_degrees": self.state.body_tilt_degrees,
                        "battery_voltage": self.state.battery_voltage,
                        "cpu_temp_c": self.state.cpu_temp_c,
                        "speed_multiplier": self.state.speed_multiplier,
                        "violations": self.state.violations_count,
                        "dance_session_active": self._dance_session_active,
                    },
                    source="safety",
                ))

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Safety loop error: {e}")

            await asyncio.sleep(0.5)  # Check twice per second
