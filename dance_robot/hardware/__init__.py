# hardware/__init__.py — Hardware abstraction layer for Dance Robot
#
# This package contains all hardware interface modules:
# - servo_driver.py: PCA9685 18-channel servo controller
# - sense_hat.py: Sense HAT (B) — IMU, environmental sensors, LED matrix, joystick
# - kinematics.py: Inverse/forward kinematics for 18DOF hexapod
#
# LEARNING NOTE: The hardware layer is the bridge between software and
# physical components. Every hardware module supports mock mode, allowing
# full development and testing without real hardware.
#
# WHY: Separating hardware into its own package keeps the codebase clean.
# Higher-level modules (dance engine, safety, cortex) don't need to know
# about I2C addresses or PWM frequencies — they just call high-level APIs.
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

# Hardware modules are imported lazily to support mock mode.
# This means the package can be imported even if hardware libraries
# (lgpio, adafruit_blinka, etc.) are not installed.
#
# WHY: Lazy imports prevent ImportError at package load time. The actual
# hardware initialization happens in each module's start() method, where
# we can gracefully fall back to mock mode.

__all__ = [
    "ServoDriver",
    "SenseHAT",
    "Kinematics",
]
