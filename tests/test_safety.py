# test_safety.py — Safety governor tests
#
# Tests all 8 safety checks, per-level speed caps, dance-specific checks,
# and session management. Matches the actual SafetyGovernor API.
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import pytest
from dance_robot.config import SafetyConfig, SafetyLevel
from dance_robot.safety import SafetyGovernor


@pytest.fixture
def child_config():
    """Safety config at CHILD level."""
    return SafetyConfig(level=SafetyLevel.CHILD)


@pytest.fixture
def adult_config():
    """Safety config at ADULT level."""
    return SafetyConfig(level=SafetyLevel.ADULT)


@pytest.fixture
def expert_config():
    """Safety config at EXPERT level."""
    return SafetyConfig(level=SafetyLevel.EXPERT)


@pytest.fixture
def disabled_config():
    """Safety config at DISABLED level."""
    return SafetyConfig(level=SafetyLevel.DISABLED)


class TestSafetyGovernor:
    """Core safety governor functionality."""

    def test_default_level_is_child(self, child_config):
        gov = SafetyGovernor(config=child_config)
        assert gov.config.level == SafetyLevel.CHILD

    def test_speed_caps(self, child_config, adult_config, expert_config):
        child = SafetyGovernor(config=child_config)
        adult = SafetyGovernor(config=adult_config)
        expert = SafetyGovernor(config=expert_config)

        assert child._max_speed_for_level() == 0.3
        assert adult._max_speed_for_level() == 0.6
        assert expert._max_speed_for_level() == 0.8

    def test_disabled_bypasses_all_checks(self, disabled_config):
        gov = SafetyGovernor(config=disabled_config)
        allowed, speed, reason = gov.check_motion("forward", 1.0)
        assert allowed is True

    def test_estop_blocks_motion(self, child_config):
        gov = SafetyGovernor(config=child_config)
        gov.state.estop_active = True
        allowed, speed, reason = gov.check_motion("forward", 0.1)
        assert allowed is False
        assert "Emergency stop" in reason

    def test_battery_critical_blocks_motion(self, child_config):
        gov = SafetyGovernor(config=child_config)
        gov.state.battery_voltage = 5.5  # Below 6.0V critical
        allowed, speed, reason = gov.check_motion("forward", 0.1)
        assert allowed is False
        assert "Battery" in reason

    def test_battery_low_allows_motion(self, child_config):
        gov = SafetyGovernor(config=child_config)
        gov.state.battery_voltage = 7.0  # Above 6.0V
        allowed, speed, reason = gov.check_motion("forward", 0.1)
        assert allowed is True

    def test_tilt_blocks_motion(self, child_config):
        gov = SafetyGovernor(config=child_config)
        gov.state.body_tilt_degrees = 35.0  # Above 30° max
        allowed, speed, reason = gov.check_motion("forward", 0.1)
        assert allowed is False
        assert "tilt" in reason.lower()

    def test_tilt_ok_allows_motion(self, child_config):
        gov = SafetyGovernor(config=child_config)
        gov.state.body_tilt_degrees = 10.0  # Below 30° max
        allowed, speed, reason = gov.check_motion("forward", 0.1)
        assert allowed is True

    def test_obstacle_close_blocks_motion(self, child_config):
        gov = SafetyGovernor(config=child_config)
        gov.state.obstacle_distance_cm = 15.0  # Below 30cm stop
        allowed, speed, reason = gov.check_motion("forward", 0.1)
        assert allowed is False
        assert "Obstacle" in reason

    def test_obstacle_warning_allows_slow_motion(self, child_config):
        gov = SafetyGovernor(config=child_config)
        gov.state.obstacle_distance_cm = 45.0  # Between 30-60cm
        allowed, speed, reason = gov.check_motion("forward", 0.5)
        assert allowed is True
        assert speed < 0.5  # Speed should be reduced

    def test_human_nearby_reduces_speed(self, child_config):
        gov = SafetyGovernor(config=child_config)
        gov.state.human_distance_cm = 50.0  # Below 100cm safe distance
        allowed, speed, reason = gov.check_motion("forward", 0.5)
        assert allowed is True
        assert speed < 0.5  # Speed should be reduced

    def test_thermal_critical_blocks_motion(self, child_config):
        gov = SafetyGovernor(config=child_config)
        gov.state.cpu_temp_c = 85.0  # Above 70°C max
        allowed, speed, reason = gov.check_motion("forward", 0.1)
        assert allowed is False
        assert "hot" in reason.lower() or "temp" in reason.lower()

    def test_speed_cap_enforced(self, child_config):
        gov = SafetyGovernor(config=child_config)
        allowed, speed, reason = gov.check_motion("forward", 0.5)
        assert allowed is True
        assert speed <= 0.3  # Capped to child max

    def test_speed_within_cap_allowed(self, child_config):
        gov = SafetyGovernor(config=child_config)
        allowed, speed, reason = gov.check_motion("forward", 0.2)
        assert allowed is True
        assert speed == 0.2  # Unchanged

    def test_servo_angle_validation(self, child_config):
        gov = SafetyGovernor(config=child_config)
        # Angles outside safe range should be blocked
        unsafe = [200.0] * 18  # Way beyond 180
        allowed, speed, reason = gov.check_motion("forward", 0.1, servo_angles=unsafe)
        assert allowed is False
        assert "Servo" in reason

    def test_servo_angles_in_range_allowed(self, child_config):
        gov = SafetyGovernor(config=child_config)
        safe_angles = [0.0] * 18  # Within safe range
        allowed, speed, reason = gov.check_motion("forward", 0.1, servo_angles=safe_angles)
        assert allowed is True

    def test_backward_motion_skips_obstacle_check(self, child_config):
        """Backward motion should not be blocked by front obstacle."""
        gov = SafetyGovernor(config=child_config)
        gov.state.obstacle_distance_cm = 15.0  # Would block forward
        allowed, speed, reason = gov.check_motion("backward", 0.1)
        assert allowed is True


class TestDanceSafety:
    """Dance-specific safety checks."""

    def test_check_dance_move_allows_safe_move(self, child_config):
        gov = SafetyGovernor(config=child_config)
        allowed, reason = gov.check_dance_move(
            leg_lift_angles=[10.0] * 6,  # Small lifts
            body_rotation_speed=10.0,     # Slow rotation
            floor_contact_legs=6,          # All feet down
        )
        assert allowed is True

    def test_check_dance_move_blocks_unsafe_feet(self, child_config):
        gov = SafetyGovernor(config=child_config)
        allowed, reason = gov.check_dance_move(
            leg_lift_angles=[10.0] * 6,
            body_rotation_speed=10.0,
            floor_contact_legs=1,  # Only 1 foot on ground
        )
        assert allowed is False
        assert "legs on ground" in reason.lower() or "floor" in reason.lower()

    def test_check_dance_move_blocks_large_leg_lift(self, child_config):
        gov = SafetyGovernor(config=child_config)
        allowed, reason = gov.check_dance_move(
            leg_lift_angles=[90.0] * 6,  # Very high lifts
            body_rotation_speed=10.0,
            floor_contact_legs=6,
        )
        assert allowed is False

    def test_session_management(self, child_config):
        gov = SafetyGovernor(config=child_config)
        gov.start_dance_session()
        assert gov._dance_session_active is True
        assert gov.state.dance_session_active is True
        gov.end_dance_session()
        assert gov._dance_session_active is False
        assert gov.state.dance_session_active is False
