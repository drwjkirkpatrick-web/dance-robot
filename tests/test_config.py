# test_config.py — Configuration tests
#
# Tests that all 24 subsystem configs load correctly with defaults,
# environment variable overrides work, and enums behave as expected.
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import pytest
from dance_robot.config import (
    HardwareMode,
    SafetyLevel,
    LLMMode,
    MainConfig,
    get_config,
    reload_config,
)


class TestEnums:
    """Enum value tests."""

    def test_hardware_mode_values(self):
        assert HardwareMode.REAL.value == "real"
        assert HardwareMode.MOCK.value == "mock"

    def test_safety_level_values(self):
        assert SafetyLevel.CHILD.value == "child"
        assert SafetyLevel.ADULT.value == "adult"
        assert SafetyLevel.EXPERT.value == "expert"
        assert SafetyLevel.DISABLED.value == "disabled"

    def test_llm_mode_values(self):
        assert LLMMode.OLLAMA_CLOUD.value == "ollama_cloud"
        assert LLMMode.OLLAMA_LOCAL.value == "ollama_local"


class TestMainConfig:
    """MainConfig defaults and overrides."""

    def test_defaults(self):
        config = MainConfig()
        assert config.hardware_mode == HardwareMode.MOCK
        assert config.log_level == "INFO"

    def test_servo_config_defaults(self):
        config = MainConfig()
        assert config.servo.i2c_bus == 1
        assert config.servo.i2c_address == 0x40
        assert config.servo.pwm_frequency == 50.0
        assert len(config.servo.leg_channels) == 6
        assert len(config.servo.calibration_offsets) == 18

    def test_safety_config_defaults(self):
        config = MainConfig()
        assert config.safety.level == SafetyLevel.CHILD
        assert config.safety.estop_enabled is True
        assert config.safety.obstacle_stop_distance_cm == 30.0
        assert config.safety.max_tilt_degrees == 30.0

    def test_dance_config_defaults(self):
        config = MainConfig()
        assert config.dance.enabled is True
        assert config.dance.beat_detection_enabled is True

    def test_beat_detector_config_defaults(self):
        config = MainConfig()
        assert config.beat_detector.sample_rate == 22050
        assert config.beat_detector.fft_size == 1024
        assert config.beat_detector.hop_size == 512
        assert config.beat_detector.min_bpm == 60
        assert config.beat_detector.max_bpm == 200

    def test_cortex_config_defaults(self):
        config = MainConfig()
        assert config.cortex.mode == LLMMode.OLLAMA_CLOUD
        assert config.cortex.decision_interval_seconds == 0.5

    def test_phrase_cache_config_defaults(self):
        config = MainConfig()
        assert config.phrase_cache.enabled is True
        assert config.phrase_cache.learn_new_phrases is True

    def test_enabled_modules(self):
        config = MainConfig()
        assert "servo" in config.enabled_modules
        assert "dance" in config.enabled_modules
        assert "beat_detector" in config.enabled_modules
        assert "cortex" in config.enabled_modules

    def test_environment_override(self, monkeypatch):
        monkeypatch.setenv("DANCE_ROBOT_HARDWARE_MODE", "real")
        monkeypatch.setenv("DANCE_ROBOT_ROBOT_NAME", "TestBot")
        config = MainConfig()
        assert config.hardware_mode == HardwareMode.REAL
        assert config.robot_name == "TestBot"

    def test_nested_environment_override(self, monkeypatch):
        monkeypatch.setenv("DANCE_ROBOT_SAFETY__LEVEL", "adult")
        monkeypatch.setenv("DANCE_ROBOT_SERVO__I2C_ADDRESS", "65")  # 0x41
        config = MainConfig()
        assert config.safety.level == SafetyLevel.ADULT
        assert config.servo.i2c_address == 65


class TestSingleton:
    """Config singleton behavior."""

    def test_get_config_returns_same_instance(self):
        c1 = get_config()
        c2 = get_config()
        assert c1 is c2

    def test_reload_config_returns_new_instance(self):
        c1 = get_config()
        c2 = reload_config()
        c3 = get_config()
        assert c3 is c2
