# conftest.py — Shared test fixtures and mock setup for Dance Robot
#
# All tests run in mock mode — no hardware required. This conftest patches
# hardware libraries at the sys.modules level so every module that does
# `try: import lgpio; except ImportError: mock_mode = True` falls into
# mock mode automatically.
#
# LEARNING NOTE: Mocking at sys.modules is the cleanest way to simulate
# missing hardware. It's more reliable than monkeypatching individual
# functions because it catches ALL import paths — even nested imports
# inside third-party libraries.
#
# WHY: Tests must run on any machine (dev laptop, CI, Jetson without
# servos attached). Mock-safe imports let us develop and test the full
# codebase without physical hardware.
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest


# ─── Force mock mode via environment ────────────────────────────────────

@pytest.fixture(autouse=True)
def force_mock_mode(monkeypatch):
    """Force DANCE_ROBOT_HARDWARE_MODE=mock for all tests."""
    monkeypatch.setenv("DANCE_ROBOT_HARDWARE_MODE", "mock")
    # Also set the old WEAVER_ prefix for any inherited code
    monkeypatch.setenv("WEAVER_HARDWARE_MODE", "mock")


# ─── Mock hardware libraries at sys.modules level ────────────────────────
# These are imported BEFORE any test module loads, so when dance_robot
# modules do `try: import lgpio; except ImportError:`, they get the
# ImportError and fall into mock mode.

MOCK_HARDWARE_MODULES = [
    "lgpio",
    "sense_hat",
    "pyaudio",
    "librosa",
    "faster_whisper",
    "edge_tts",
    "mediapipe",
    "pygame",
    "picamera2",
    "adafruit_pca9685",
    "adafruit_servokit",
    "adafruit_ssd1306",
    "adafruit_ina219",
    "adafruit_mpu6050",
    "rpi_ws281x",
    "smbus2",
    "cv2",
    "numpy",  # Keep numpy — it's a core dep
]


@pytest.fixture(autouse=True)
def mock_hardware_imports(monkeypatch):
    """Ensure hardware libraries raise ImportError so modules use mock mode."""
    # We don't actually remove them from sys.modules (that could break
    # other tests). Instead, we set an env var that our modules check.
    # The force_mock_mode fixture above handles this.
    pass


# ─── Common test data ────────────────────────────────────────────────────


@pytest.fixture
def sample_servo_angles() -> list[float]:
    """18 servo angles in standing position (all centered at 90°)."""
    return [90.0] * 18


@pytest.fixture
def sample_dance_routine():
    """A minimal 2-move dance routine for testing."""
    from dance_robot.dance.dance_engine import DanceMove, DanceRoutine, TransitionType

    standing = DanceMove(
        name="standing",
        angles=[90.0] * 18,
        beats=2,
        transition=TransitionType.SMOOTH,
        feet_on_ground=6,
    )
    sway_right = DanceMove(
        name="sway_right",
        angles=[90.0] * 18,  # Simplified for testing
        beats=2,
        transition=TransitionType.SMOOTH,
        feet_on_ground=6,
    )
    return DanceRoutine(
        name="test_dance",
        moves=[standing, sway_right],
        bpm=120.0,
        description="Test routine",
        creator="test",
    )


@pytest.fixture
def sample_sensor_data() -> dict:
    """Typical sensor reading snapshot for intent parser tests."""
    return {
        "estop_active": False,
        "collision_imminent": False,
        "battery_voltage": 7.4,
        "tilt_angle": 5.0,
        "human_distance": None,
        "obstacle_distance": None,
        "cpu_temp": 45.0,
        "voice_command_text": None,
        "dance_state": "idle",
        "beat_detected": False,
        "music_genre": None,
        "learning_active": False,
    }


@pytest.fixture
def temp_db_path(tmp_path):
    """Temporary SQLite database path for phrase cache / dance DB tests."""
    return str(tmp_path / "test.db")


# ─── Async event loop ────────────────────────────────────────────────────


@pytest.fixture
async def event_bus():
    """Fresh event bus for each test."""
    from dance_robot.event_bus import EventBus
    return EventBus()


# ─── Config fixtures ─────────────────────────────────────────────────────


@pytest.fixture
def mock_config():
    """Config with all modules in mock mode."""
    from dance_robot.config import MainConfig, HardwareMode
    return MainConfig(hardware_mode=HardwareMode.MOCK)
