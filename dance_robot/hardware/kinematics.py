# kinematics.py — Inverse/forward kinematics for 18DOF hexapod
#
# This module handles all the math that converts between:
# - Body pose (x, y, z, roll, pitch, yaw) → 18 servo angles (inverse kinematics)
# - 18 servo angles → foot positions in 3D space (forward kinematics)
# - Gait patterns (tripod, wave, ripple) → timed servo angle sequences
# - Dance poses → expressive 18-angle configurations
#
# LEARNING NOTE: Kinematics is the mathematical bridge between "I want the
# robot to be here" and "set servo 7 to 134.5 degrees." It's pure math —
# no hardware dependencies — which makes it fully testable in mock mode.
#
# WHY: A hexapod has 18 degrees of freedom. Manually specifying all 18
# angles for every pose is impossible. Kinematics lets us work in intuitive
# coordinates (body position, orientation) and automatically computes the
# required servo angles.
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import math
from typing import Any

import numpy as np
from loguru import logger

from dance_robot.config import GaitConfig, get_config


class Kinematics:
    """Inverse and forward kinematics for 18DOF hexapod.

    LEG GEOMETRY (all measurements in mm):
    - coxa_length: horizontal offset from body to femur joint
    - femur_length: length of the femur (upper leg segment)
    - tibia_length: length of the tibia (lower leg segment)

    COORDINATE SYSTEM:
    - X: forward (robot's heading)
    - Y: left (robot's left side)
    - Z: up (against gravity)
    - Origin: center of robot body, at ground level when standing

    LEG LAYOUT (top-down view):
    ```
         Front
           ^
           |
      L0  ---  R5     (L0 = Front-Left,  R5 = Front-Right)
      L1  ---  R4     (L1 = Mid-Left,     R4 = Mid-Right)
      L2  ---  R3     (L2 = Rear-Left,    R3 = Rear-Right)
    ```
    Leg indices 0-2 are left side, 3-5 are right side.

    LEARNING NOTE: The hexapod uses a symmetric leg layout. Left and right
    legs are mirror images. This simplifies gait generation — tripod gait
    alternates between legs {0, 2, 4} and {1, 3, 5}.

    WHY: Symmetric layout means we can compute kinematics for one side and
    mirror it for the other. This halves the computational complexity.
    """

    # ── Leg attachment points on the body (mm) ──
    # These define where each leg's coxa joint attaches to the body frame.
    # X is forward, Y is left (positive = left side, negative = right side).
    #
    # WHY: The attachment points determine the robot's stance width and
    # length. Wider stance = more stable but slower. Narrower = faster
    # but more prone to tipping.
    LEG_ORIGINS: list[tuple[float, float, float]] = [
        (80.0, 60.0, 0.0),    # Leg 0: Front-Left
        (0.0, 70.0, 0.0),     # Leg 1: Mid-Left
        (-80.0, 60.0, 0.0),   # Leg 2: Rear-Left
        (-80.0, -60.0, 0.0),  # Leg 3: Rear-Right
        (0.0, -70.0, 0.0),    # Leg 4: Mid-Right
        (80.0, -60.0, 0.0),   # Leg 5: Front-Right
    ]

    def __init__(self, config: GaitConfig | None = None):
        """Initialize the kinematics engine.

        Args:
            config: Gait configuration. If None, loads from global config.
        """
        cfg = get_config()
        self.config: GaitConfig = config or cfg.gait

        # ── Leg segment lengths (mm) ──
        # LEARNING NOTE: These are the physical dimensions of each leg
        # segment. They determine the robot's reach and step height.
        #
        # WHY: Accurate segment lengths are critical. A 1mm error in
        # femur_length translates to ~1° error in servo angle, which
        # compounds over 3 joints to ~3° foot position error.
        self.coxa_length: float = 40.0   # Horizontal offset (mm)
        self.femur_length: float = 60.0  # Upper leg segment (mm)
        self.tibia_length: float = 80.0  # Lower leg segment (mm)

        # Current body pose
        self._body_pose: tuple[float, float, float, float, float, float] = (
            0.0, 0.0, self.config.body_height, 0.0, 0.0, 0.0
        )

        # Current foot positions (world frame, mm)
        self._foot_positions: list[tuple[float, float, float]] = [
            (0.0, 0.0, 0.0) for _ in range(6)
        ]

        logger.info(
            "📐 Kinematics initialized (coxa={}mm, femur={}mm, tibia={}mm, body_height={}mm)",
            self.coxa_length, self.femur_length, self.tibia_length,
            self.config.body_height,
        )

    # ─── Lifecycle ────────────────────────────────────────────────────

    async def start(self) -> None:
        """Initialize kinematics (no hardware needed)."""
        logger.info("📐 Kinematics engine started")
        # Compute initial standing pose
        self._foot_positions = self._compute_default_foot_positions()

    async def stop(self) -> None:
        """Stop kinematics engine."""
        logger.info("📐 Kinematics engine stopped")

    # ─── Default Foot Positions ───────────────────────────────────────

    def _compute_default_foot_positions(self) -> list[tuple[float, float, float]]:
        """Compute default foot positions for a neutral standing pose.

        LEARNING NOTE: In the default stance, all feet are on the ground
        at positions that form a stable hexagon around the body. The feet
        are positioned slightly outward from the leg origins for stability.

        WHY: A wide, symmetric stance is the most stable configuration.
        The robot starts here and all movements are relative to this pose.
        """
        positions = []
        for leg_idx in range(6):
            origin = self.LEG_ORIGINS[leg_idx]
            # Default foot position: outward and down from leg origin
            # X: same as origin (no forward/back offset)
            # Y: outward from body (positive for left, negative for right)
            # Z: on the ground (negative = below body)
            y_sign = 1 if leg_idx < 3 else -1  # Left legs positive Y
            foot_x = origin[0] + 30.0  # Slightly forward
            foot_y = origin[1] + y_sign * 60.0  # Outward
            foot_z = -self.config.body_height  # On the ground
            positions.append((foot_x, foot_y, foot_z))
        return positions

    # ─── Inverse Kinematics ───────────────────────────────────────────

    def body_to_leg_angles(
        self,
        body_pose: tuple[float, float, float, float, float, float],
        leg_index: int,
    ) -> tuple[float, float, float]:
        """Compute (coxa, femur, tibia) angles for a single leg.

        This is the core inverse kinematics (IK) calculation. Given a body
        pose and leg index, it computes the three joint angles needed to
        place that leg's foot at the correct position.

        LEARNING NOTE: The IK for a 3-DOF leg is solved analytically:
        1. Transform target foot position from world frame to leg frame
        2. Coxa angle = atan2(y, x) in the horizontal plane
        3. Use law of cosines to solve the 2-DOF planar arm (femur + tibia)

        WHY: Analytical IK is faster and more reliable than numerical
        methods (no iteration, no convergence issues). For a 3-DOF leg,
        the analytical solution is straightforward.

        Args:
            body_pose: (x, y, z, roll, pitch, yaw) in world frame.
                       x, y, z in mm; roll, pitch, yaw in degrees.
            leg_index: Which leg (0-5).

        Returns:
            Tuple of (coxa_angle, femur_angle, tibia_angle) in degrees.
        """
        if not 0 <= leg_index < 6:
            logger.error(f"Invalid leg index: {leg_index}")
            return (90.0, 90.0, 90.0)

        # ── Step 1: Get the target foot position in world frame ──
        # For now, we use the default foot position offset by body pose.
        # In a full implementation, the gait engine would provide target
        # foot positions for each leg.
        default_foot = self._compute_default_foot_positions()[leg_index]

        # Apply body translation
        bx, by, bz, roll, pitch, yaw = body_pose
        target_world = (
            default_foot[0] + bx,
            default_foot[1] + by,
            default_foot[2] + bz,
        )

        # ── Step 2: Transform to leg-local frame ──
        # The leg origin is where the coxa attaches to the body.
        # We need the foot position relative to this origin.
        origin = self.LEG_ORIGINS[leg_index]

        # Apply body rotation (roll, pitch, yaw) to the foot position
        # relative to the body center
        roll_rad = math.radians(roll)
        pitch_rad = math.radians(pitch)
        yaw_rad = math.radians(yaw)

        # Rotation matrix: ZYX Euler angles (yaw → pitch → roll)
        # WHY: This is the standard aerospace convention. Yaw first
        # (heading), then pitch, then roll.
        cr, sr = math.cos(roll_rad), math.sin(roll_rad)
        cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
        cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)

        # Position of foot relative to body center
        dx = target_world[0] - bx
        dy = target_world[1] - by
        dz = target_world[2] - bz

        # Apply inverse rotation to get foot position in body frame
        # R = Rz(yaw) * Ry(pitch) * Rx(roll)
        # We need R^T * [dx, dy, dz]
        # First rotate by -yaw
        rx1 = dx * cy + dy * sy
        ry1 = -dx * sy + dy * cy
        rz1 = dz

        # Then rotate by -pitch
        rx2 = rx1 * cp - rz1 * sp
        ry2 = ry1
        rz2 = rx1 * sp + rz1 * cp

        # Then rotate by -roll
        rx3 = rx2
        ry3 = ry2 * cr + rz2 * sr
        rz3 = -ry2 * sr + rz2 * cr

        # Now (rx3, ry3, rz3) is the foot position in body frame
        # Subtract leg origin to get foot position in leg frame
        leg_x = rx3 - origin[0]
        leg_y = ry3 - origin[1]
        leg_z = rz3 - origin[2]

        # ── Step 3: Compute coxa angle (horizontal rotation) ──
        # WHY: The coxa rotates in the XY plane. atan2 gives the angle
        # from the X axis to the foot projection in the XY plane.
        coxa_angle_rad = math.atan2(leg_y, leg_x)
        coxa_angle = math.degrees(coxa_angle_rad)

        # ── Step 4: Compute distance in the horizontal plane ──
        # This is the distance from the coxa joint to the foot projection
        # in the XY plane, minus the coxa length.
        horizontal_dist = math.sqrt(leg_x ** 2 + leg_y ** 2) - self.coxa_length
        horizontal_dist = max(0.0, horizontal_dist)  # Can't be negative

        # ── Step 5: Solve the 2-DOF planar arm (femur + tibia) ──
        # We have a triangle: femur, tibia, and the line from femur joint
        # to the foot. The vertical distance is leg_z (negative = down).
        #
        # Using law of cosines:
        #   d² = femur² + tibia² - 2*femur*tibia*cos(π - tibia_angle)
        #   d² = femur² + tibia² + 2*femur*tibia*cos(tibia_angle)
        #
        # Where d is the distance from femur joint to foot:
        #   d² = horizontal_dist² + leg_z²

        d_squared = horizontal_dist ** 2 + leg_z ** 2
        d = math.sqrt(d_squared)

        # Clamp d to physically reachable range
        max_reach = self.femur_length + self.tibia_length
        min_reach = abs(self.femur_length - self.tibia_length)
        d = max(min_reach, min(max_reach, d))

        # Law of cosines for tibia angle (angle at the knee)
        # cos(tibia_angle) = (femur² + tibia² - d²) / (2 * femur * tibia)
        cos_tibia = (
            (self.femur_length ** 2 + self.tibia_length ** 2 - d ** 2) /
            (2 * self.femur_length * self.tibia_length)
        )
        cos_tibia = max(-1.0, min(1.0, cos_tibia))  # Clamp for numerical stability
        tibia_angle_rad = math.acos(cos_tibia)

        # Law of cosines for femur angle (angle at the hip)
        # First, find the angle between femur and the line to foot
        # cos(alpha) = (femur² + d² - tibia²) / (2 * femur * d)
        cos_alpha = (
            (self.femur_length ** 2 + d ** 2 - self.tibia_length ** 2) /
            (2 * self.femur_length * d)
        )
        cos_alpha = max(-1.0, min(1.0, cos_alpha))
        alpha_rad = math.acos(cos_alpha)

        # The femur angle is the angle from vertical to the femur
        # It's the sum of: angle to foot from horizontal + alpha
        # angle_to_foot = atan2(-leg_z, horizontal_dist)
        # WHY: leg_z is negative (down), so -leg_z is positive (up from foot)
        angle_to_foot_rad = math.atan2(-leg_z, horizontal_dist)
        femur_angle_rad = angle_to_foot_rad + alpha_rad

        # Convert to degrees
        femur_angle = math.degrees(femur_angle_rad)
        tibia_angle = math.degrees(tibia_angle_rad)

        # ── Step 6: Adjust angles to servo convention (90° = center) ──
        # WHY: Our servos use 90° as the center/neutral position.
        # The IK computes angles from a different reference, so we
        # need to offset them to the servo convention.
        #
        # Coxa: 0° = forward, 90° = center. Our atan2 gives 0° = forward.
        #   Servo angle = 90° + coxa_angle
        #
        # Femur: 0° = horizontal forward, 90° = straight down.
        #   Our femur_angle is from vertical. Servo angle = 90° - femur_angle
        #
        # Tibia: 0° = fully extended, 180° = fully folded.
        #   Our tibia_angle is the knee bend. Servo angle = 180° - tibia_angle

        servo_coxa = 90.0 + coxa_angle
        servo_femur = 90.0 - femur_angle
        servo_tibia = 180.0 - tibia_angle

        # Clamp to valid servo range
        servo_coxa = max(0.0, min(180.0, servo_coxa))
        servo_femur = max(0.0, min(180.0, servo_femur))
        servo_tibia = max(0.0, min(180.0, servo_tibia))

        return (servo_coxa, servo_femur, servo_tibia)

    def compute_all_leg_angles(
        self,
        body_pose: tuple[float, float, float, float, float, float],
    ) -> list[float]:
        """Compute all 18 servo angles for a given body pose.

        LEARNING NOTE: This is the main entry point for pose control.
        Given a body pose (position + orientation), it computes all 18
        servo angles needed to achieve that pose.

        WHY: Higher-level code (dance engine, gait engine) works in body
        coordinates. This method bridges body coordinates to servo angles.

        Args:
            body_pose: (x, y, z, roll, pitch, yaw).

        Returns:
            List of 18 servo angles in degrees.
        """
        angles = []
        for leg_idx in range(6):
            coxa, femur, tibia = self.body_to_leg_angles(body_pose, leg_idx)
            angles.extend([coxa, femur, tibia])
        return angles

    # ─── Forward Kinematics ───────────────────────────────────────────

    def leg_angles_to_foot_position(
        self,
        angles: tuple[float, float, float],
        leg_index: int,
    ) -> tuple[float, float, float]:
        """Compute foot position from joint angles (forward kinematics).

        LEARNING NOTE: Forward kinematics (FK) is the inverse of IK.
        Given joint angles, it computes where the foot is in 3D space.
        FK is useful for:
        - Verifying IK solutions
        - Computing foot trajectories
        - Collision detection

        WHY: FK lets us check if a computed pose is physically valid.
        If FK gives a foot position that's underground or inside the body,
        the IK solution is invalid.

        Args:
            angles: (coxa, femur, tibia) angles in degrees (servo convention).
            leg_index: Which leg (0-5).

        Returns:
            Foot position (x, y, z) in leg-local frame (mm).
        """
        coxa_deg, femur_deg, tibia_deg = angles

        # Convert from servo convention to IK convention
        coxa_rad = math.radians(coxa_deg - 90.0)
        femur_rad = math.radians(90.0 - femur_deg)
        tibia_rad = math.radians(180.0 - tibia_deg)

        # ── Compute foot position ──
        # The foot position is the sum of vectors:
        # coxa_vector + femur_vector + tibia_vector

        # Coxa: horizontal offset in the direction of coxa_angle
        coxa_x = self.coxa_length * math.cos(coxa_rad)
        coxa_y = self.coxa_length * math.sin(coxa_rad)
        coxa_z = 0.0

        # Femur: extends from coxa end, angled by femur_rad from vertical
        # The femur lies in the vertical plane aligned with the coxa direction
        femur_horizontal = self.femur_length * math.sin(femur_rad)
        femur_x = femur_horizontal * math.cos(coxa_rad)
        femur_y = femur_horizontal * math.sin(coxa_rad)
        femur_z = -self.femur_length * math.cos(femur_rad)

        # Tibia: extends from femur end, angled by (femur_rad + tibia_rad)
        # The tibia continues in the same vertical plane
        total_vertical_angle = femur_rad + tibia_rad
        tibia_horizontal = self.tibia_length * math.sin(total_vertical_angle)
        tibia_x = tibia_horizontal * math.cos(coxa_rad)
        tibia_y = tibia_horizontal * math.sin(coxa_rad)
        tibia_z = -self.tibia_length * math.cos(total_vertical_angle)

        # Sum all vectors
        foot_x = coxa_x + femur_x + tibia_x
        foot_y = coxa_y + femur_y + tibia_y
        foot_z = coxa_z + femur_z + tibia_z

        # Add leg origin offset
        origin = self.LEG_ORIGINS[leg_index]
        foot_x += origin[0]
        foot_y += origin[1]
        foot_z += origin[2]

        return (foot_x, foot_y, foot_z)

    # ─── Gait Generation ──────────────────────────────────────────────

    def generate_tripod_gait(
        self,
        direction: str = "forward",
        step_length: float | None = None,
        step_height: float | None = None,
        num_steps: int = 10,
    ) -> list[list[float]]:
        """Generate a tripod gait sequence.

        LEARNING NOTE: Tripod gait is the fastest and most stable hexapod
        gait. Three legs are on the ground at all times (forming a tripod),
        while the other three legs move forward. The tripod alternates:
        - Phase 1: Legs {0, 2, 4} on ground, legs {1, 3, 5} swing forward
        - Phase 2: Legs {1, 3, 5} on ground, legs {0, 2, 4} swing forward

        WHY: Tripod gait is the default for dancing because it provides
        maximum stability at high speeds. The robot can move quickly
        while always having 3 legs firmly planted.

        Args:
            direction: "forward", "backward", "left", "right".
            step_length: Forward travel per step (mm). Default from config.
            step_height: Leg lift height (mm). Default from config.
            num_steps: Number of pose frames to generate.

        Returns:
            List of pose frames, each being a list of 18 servo angles.
        """
        step_len = step_length or self.config.step_length
        step_h = step_height or self.config.step_height

        # Direction multiplier
        dir_mult = 1.0 if direction == "forward" else -1.0

        poses = []
        for i in range(num_steps):
            # Phase within the gait cycle (0.0 to 1.0)
            phase = i / num_steps

            # Tripod groups
            # Group A: legs {0, 2, 4} — on ground during phase 0.0-0.5
            # Group B: legs {1, 3, 5} — on ground during phase 0.5-1.0
            group_a_swing = phase > 0.5  # Group A swings in second half
            group_b_swing = phase <= 0.5  # Group B swings in first half

            # Swing progress (0.0 to 1.0 within each half)
            if group_a_swing:
                swing_progress = (phase - 0.5) * 2.0  # 0.0 → 1.0
            else:
                swing_progress = phase * 2.0  # 0.0 → 1.0

            # Body pose: slight forward lean, small vertical bounce
            body_x = dir_mult * step_len * phase
            body_z = self.config.body_height + step_h * 0.1 * math.sin(phase * math.pi)

            body_pose = (body_x, 0.0, body_z, 0.0, 0.0, 0.0)

            # Compute angles for all legs
            angles = self.compute_all_leg_angles(body_pose)

            # Modify swing leg angles to lift feet
            for leg_idx in range(6):
                is_group_a = leg_idx in (0, 2, 4)
                is_swinging = (is_group_a and group_a_swing) or (not is_group_a and group_b_swing)

                if is_swinging:
                    # Lift the leg: reduce femur angle (lift up) and adjust tibia
                    # The swing leg traces an arc: up, forward, down
                    base_idx = leg_idx * 3
                    # Femur lift: sinusoidal arc
                    lift = step_h * math.sin(swing_progress * math.pi)
                    angles[base_idx + 1] -= lift * 0.5  # Femur lifts
                    angles[base_idx + 2] += lift * 0.3  # Tibia compensates

            poses.append(angles)

        return poses

    def generate_wave_gait(
        self,
        direction: str = "forward",
        step_length: float | None = None,
        step_height: float | None = None,
        num_steps: int = 10,
    ) -> list[list[float]]:
        """Generate a wave gait sequence.

        LEARNING NOTE: Wave gait moves one leg at a time in a wave pattern
        from rear to front. It's the slowest but most stable gait — 5 legs
        are always on the ground.

        WHY: Wave gait is used for slow, ceremonial dances where smooth,
        flowing movement is more important than speed. It looks more
        natural and organic than tripod gait.

        Args:
            direction: "forward", "backward", "left", "right".
            step_length: Forward travel per step (mm).
            step_height: Leg lift height (mm).
            num_steps: Number of pose frames.

        Returns:
            List of pose frames, each being a list of 18 servo angles.
        """
        step_len = step_length or self.config.step_length * 0.5  # Slower
        step_h = step_height or self.config.step_height
        dir_mult = 1.0 if direction == "forward" else -1.0

        poses = []
        for i in range(num_steps):
            phase = i / num_steps

            # Wave order: legs move in sequence 2→1→0→5→4→3
            # (rear-left → mid-left → front-left → front-right → mid-right → rear-right)
            wave_order = [2, 1, 0, 5, 4, 3]

            # Each leg gets 1/6 of the cycle
            body_x = dir_mult * step_len * phase
            body_z = self.config.body_height

            body_pose = (body_x, 0.0, body_z, 0.0, 0.0, 0.0)
            angles = self.compute_all_leg_angles(body_pose)

            # Determine which leg is swinging
            swing_leg = wave_order[int(phase * 6) % 6]
            swing_progress = (phase * 6) % 1.0

            # Lift the swinging leg
            base_idx = swing_leg * 3
            lift = step_h * math.sin(swing_progress * math.pi)
            angles[base_idx + 1] -= lift * 0.5
            angles[base_idx + 2] += lift * 0.3

            poses.append(angles)

        return poses

    def generate_ripple_gait(
        self,
        direction: str = "forward",
        step_length: float | None = None,
        step_height: float | None = None,
        num_steps: int = 10,
    ) -> list[list[float]]:
        """Generate a ripple gait sequence.

        LEARNING NOTE: Ripple gait is a compromise between tripod (fast)
        and wave (stable). Two legs move at a time in a ripple pattern.
        It's smoother than tripod but faster than wave.

        WHY: Ripple gait is good for medium-tempo dances where you want
        a balance of speed and smoothness.

        Args:
            direction: "forward", "backward", "left", "right".
            step_length: Forward travel per step (mm).
            step_height: Leg lift height (mm).
            num_steps: Number of pose frames.

        Returns:
            List of pose frames, each being a list of 18 servo angles.
        """
        step_len = step_length or self.config.step_length * 0.7
        step_h = step_height or self.config.step_height
        dir_mult = 1.0 if direction == "forward" else -1.0

        poses = []
        for i in range(num_steps):
            phase = i / num_steps

            # Ripple pairs: (2,4), (1,5), (0,3) — diagonal pairs
            ripple_pairs = [(2, 4), (1, 5), (0, 3)]
            pair_idx = int(phase * 3) % 3
            swing_pair = ripple_pairs[pair_idx]
            swing_progress = (phase * 3) % 1.0

            body_x = dir_mult * step_len * phase
            body_z = self.config.body_height

            body_pose = (body_x, 0.0, body_z, 0.0, 0.0, 0.0)
            angles = self.compute_all_leg_angles(body_pose)

            # Lift both legs in the swing pair
            for leg_idx in swing_pair:
                base_idx = leg_idx * 3
                lift = step_h * math.sin(swing_progress * math.pi)
                angles[base_idx + 1] -= lift * 0.5
                angles[base_idx + 2] += lift * 0.3

            poses.append(angles)

        return poses

    # ─── Dance-Specific Methods ───────────────────────────────────────

    def compute_dance_pose(
        self,
        body_roll: float = 0.0,
        body_pitch: float = 0.0,
        body_yaw: float = 0.0,
        body_height: float | None = None,
    ) -> list[float]:
        """Compute 18 servo angles for a dance pose.

        LEARNING NOTE: Dance poses are expressive body configurations.
        Unlike walking gaits (which optimize for stability and forward
        motion), dance poses optimize for visual impact:
        - Body roll: leaning side-to-side (salsa hips)
        - Body pitch: bowing forward/back (dramatic poses)
        - Body yaw: twisting (spin moves)
        - Body height: crouching low or standing tall

        WHY: Dance is about expression, not efficiency. The same kinematics
        engine that computes walking gaits can compute dramatic poses by
        using larger angles and asymmetric configurations.

        Args:
            body_roll: Body roll angle in degrees (side-to-side lean).
            body_pitch: Body pitch angle in degrees (forward-back lean).
            body_yaw: Body yaw angle in degrees (twist).
            body_height: Body height in mm (None = default).

        Returns:
            List of 18 servo angles in degrees.
        """
        height = body_height or self.config.body_height

        # Clamp dance parameters to safe ranges
        body_roll = max(-30.0, min(30.0, body_roll))
        body_pitch = max(-30.0, min(30.0, body_pitch))
        body_yaw = max(-45.0, min(45.0, body_yaw))
        height = max(self.config.body_height_min, min(self.config.body_height_max, height))

        body_pose = (0.0, 0.0, height, body_roll, body_pitch, body_yaw)
        return self.compute_all_leg_angles(body_pose)

    def compute_dance_sequence(
        self,
        moves: list[dict[str, float]],
        transition_steps: int = 20,
    ) -> list[list[float]]:
        """Compute a sequence of dance poses with smooth transitions.

        LEARNING NOTE: A dance is a sequence of poses with smooth
        transitions between them. This method takes a list of pose
        descriptors and generates interpolated servo angles for each
        transition.

        WHY: Jumping directly from one pose to another looks robotic.
        Smooth transitions make the dance look fluid and natural.

        Args:
            moves: List of move descriptors, each with optional keys:
                   roll, pitch, yaw, height, hold_duration.
            transition_steps: Number of interpolation steps between poses.

        Returns:
            List of pose frames, each being a list of 18 servo angles.
        """
        if not moves:
            return [self.compute_dance_pose()]

        sequence = []
        prev_angles = self.compute_dance_pose()

        for move in moves:
            # Compute target pose
            target_angles = self.compute_dance_pose(
                body_roll=move.get("roll", 0.0),
                body_pitch=move.get("pitch", 0.0),
                body_yaw=move.get("yaw", 0.0),
                body_height=move.get("height"),
            )

            # Interpolate from previous to target
            for step in range(transition_steps):
                progress = (step + 1) / transition_steps
                # Cosine easing for smooth motion
                eased = 0.5 * (1.0 - math.cos(math.pi * progress))
                interpolated = [
                    p + (t - p) * eased
                    for p, t in zip(prev_angles, target_angles)
                ]
                sequence.append(interpolated)

            # Hold the pose if specified
            hold_duration = move.get("hold_duration", 0.0)
            if hold_duration > 0:
                hold_frames = int(hold_duration / 0.02)  # 50Hz frame rate
                for _ in range(hold_frames):
                    sequence.append(list(target_angles))

            prev_angles = target_angles

        return sequence

    # ─── Utility Methods ──────────────────────────────────────────────

    def get_body_pose(self) -> dict[str, float]:
        """Get current body pose.

        Returns:
            Dict with x, y, z, roll, pitch, yaw.
        """
        return {
            "x": self._body_pose[0],
            "y": self._body_pose[1],
            "z": self._body_pose[2],
            "roll": self._body_pose[3],
            "pitch": self._body_pose[4],
            "yaw": self._body_pose[5],
        }

    def set_body_pose(self, pose: tuple[float, float, float, float, float, float]) -> None:
        """Set the current body pose.

        Args:
            pose: (x, y, z, roll, pitch, yaw).
        """
        self._body_pose = pose

    def get_foot_positions(self) -> list[dict[str, float]]:
        """Get current foot positions.

        Returns:
            List of dicts with x, y, z for each foot.
        """
        return [
            {"x": fp[0], "y": fp[1], "z": fp[2]}
            for fp in self._foot_positions
        ]

    def get_status(self) -> dict[str, Any]:
        """Get kinematics status for dashboard.

        Returns:
            Dict with kinematics parameters and state.
        """
        return {
            "coxa_length_mm": self.coxa_length,
            "femur_length_mm": self.femur_length,
            "tibia_length_mm": self.tibia_length,
            "body_pose": self.get_body_pose(),
            "foot_positions": self.get_foot_positions(),
            "num_legs": 6,
            "joints_per_leg": 3,
            "total_dof": 18,
        }
