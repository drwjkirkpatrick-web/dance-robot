# servo_driver.py — PCA9685 servo controller driver for 18DOF hexapod
#
# The PCA9685 is a 16-channel, 12-bit PWM controller connected via I2C.
# We use it to drive all 18 servos on the dance robot hexapod.
#
# Key concepts:
#   - PWM (Pulse Width Modulation): we control servos by sending them pulses
#     of a specific width. A standard hobby servo expects a pulse every 20ms
#     (50Hz), and the pulse width determines the angle:
#       500μs  = 0°    (12-bit value ≈ 150)
#       1500μs = 90°   (12-bit value ≈ 375, center)
#       2500μs = 180°  (12-bit value ≈ 600)
#   - The PCA9685 has a 12-bit resolution (0-4095) for the pulse width.
#     At 50Hz, one full PWM cycle = 20ms = 4096 ticks.
#     So 1 tick ≈ 4.88μs.
#   - We configure the "on" and "off" points within each cycle.
#     A pulse starts at "on" and ends at "off".
#
# Mock mode: When no hardware is present, all writes are logged but not sent.
# This allows full development and testing on any machine.
#
# LEARNING NOTE: The PCA9685 communicates over I2C. On the Raspberry Pi 5,
# I2C bus 1 is available on GPIO pins 3 (SDA) and 5 (SCL). The PCA9685
# default address is 0x40, but can be changed with solder jumpers.
#
# WHY: We use lgpio instead of adafruit_blinka because lgpio is a pure C
# library with Python bindings that's faster and more reliable for real-time
# servo control. It uses the Pi's hardware PWM peripheral directly.
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import asyncio
import math
import time
from typing import Any

import numpy as np
from loguru import logger

from dance_robot.config import HardwareMode, ServoConfig, get_config
from dance_robot.event_bus import Event, EventBus, EventType, get_event_bus

# ─── Mock-safe hardware import ──────────────────────────────────────────
#
# LEARNING NOTE: We try to import lgpio (the Linux GPIO library for Pi).
# If it's not available (e.g., running on a laptop), we set a mock flag
# and all hardware operations become no-ops with logging.
#
# WHY: This pattern lets us develop and test the full servo control logic
# on any machine. The mock mode simulates servo positions in memory so
# higher-level code (kinematics, dance engine) works identically.

try:
    import lgpio  # type: ignore[import-untyped]
    _LGPIO_AVAILABLE = True
except ImportError:
    _LGPIO_AVAILABLE = False
    logger.info("🔧 lgpio not available — servo driver will use mock mode")


# ─── PCA9685 Constants ─────────────────────────────────────────────────
#
# LEARNING NOTE: These constants define the PCA9685 register map and
# PWM timing. The PCA9685 has an internal 25MHz oscillator with a
# programmable prescaler to set the PWM frequency.
#
# WHY: Using named constants instead of magic numbers makes the code
# self-documenting and easier to debug.

# PCA9685 I2C registers
PCA9685_MODE1 = 0x00          # Mode register 1
PCA9685_MODE2 = 0x01          # Mode register 2
PCA9685_PRESCALE = 0xFE       # Prescaler for PWM frequency
PCA9685_LED0_ON_L = 0x06      # First LED control register
PCA9685_ALLLED_ON_L = 0xFA    # All LED ON register (low byte)
PCA9685_ALLLED_ON_H = 0xFB    # All LED ON register (high byte)
PCA9685_ALLLED_OFF_L = 0xFC   # All LED OFF register (low byte)
PCA9685_ALLLED_OFF_H = 0xFD   # All LED OFF register (high byte)

# Mode register bits
MODE1_RESTART = 0x80          # Restart enabled
MODE1_SLEEP = 0x10            # Sleep mode (low power)
MODE1_AI = 0x20               # Auto-increment enabled

# PWM constants
PWM_RESOLUTION = 4096         # 12-bit resolution (0-4095)
OSCILLATOR_FREQ = 25_000_000  # Internal oscillator: 25 MHz


class ServoDriver:
    """PCA9685 servo controller for the 18DOF dance hexapod.

    This driver manages 18 PWM channels (6 legs × 3 joints each):
    - Coxa:  horizontal rotation (left-right swing at the body)
    - Femur: vertical rotation (lift leg up/down at the "hip")
    - Tibia: vertical rotation (extend/retract at the "knee")

    All angles are in degrees (0-180, with 90 = center).
    Calibration offsets (per-servo) are applied before writing to hardware.

    LEARNING NOTE: The leg channel mapping follows a standard hexapod layout:
    Legs 0-2 are left side (front to rear), legs 3-5 are right side (rear to front).
    This symmetric layout simplifies gait generation — left and right sides
    are mirror images.

    WHY: Consistent channel mapping is critical. If channels are swapped,
    the kinematics calculations will produce wrong leg positions and the
    robot will walk in circles or fall over.

    Mock mode:
        When hardware is unavailable, all set_angle() calls are logged
        to debug output instead of being sent to the PCA9685. This allows
        full development on any machine without real servos.
    """

    # ── Leg channel mapping ──
    # 6 legs × 3 joints = 18 channels
    # Leg order: Front-Left, Mid-Left, Rear-Left, Rear-Right, Mid-Right, Front-Right
    # Joint order per leg: [coxa, femur, tibia]
    LEG_CHANNELS: list[list[int]] = [
        [0, 1, 2],    # Leg 0: Front-Left
        [3, 4, 5],    # Leg 1: Mid-Left
        [6, 7, 8],    # Leg 2: Rear-Left
        [9, 10, 11],  # Leg 3: Rear-Right
        [12, 13, 14], # Leg 4: Mid-Right
        [15, 16, 17], # Leg 5: Front-Right
    ]

    # Joint indices within a leg
    COXA = 0   # Horizontal rotation (swing left/right)
    FEMUR = 1  # Vertical rotation at hip (lift up/down)
    TIBIA = 2  # Vertical rotation at knee (extend/retract)

    def __init__(self, config: ServoConfig | None = None):
        """Initialize the servo driver.

        Args:
            config: Servo configuration. If None, loads from global config.
        """
        cfg = get_config()
        self.config: ServoConfig = config or cfg.servo
        self.hardware_mode: HardwareMode = cfg.hardware_mode
        self.bus: EventBus = get_event_bus()

        # Hardware handle (lgpio chip handle)
        self._chip: Any = None
        self._i2c_handle: Any = None

        # Determine if we should use mock mode
        self._mock: bool = self._should_use_mock()

        # Track current angles for status queries and smooth transitions
        # WHY: We need to know current positions to compute smooth interpolation
        self._current_angles: list[float] = [90.0] * 18  # All centered at startup

        # Servo enable state
        self._enabled: bool = False

        # PWM frequency tracking
        self._frequency: float = self.config.pwm_frequency

        logger.info(
            "🔧 Servo driver initialized (mode: {}, channels: 18, freq: {}Hz)",
            "MOCK" if self._mock else "REAL",
            self._frequency,
        )

    def _should_use_mock(self) -> bool:
        """Check whether to use mock mode.

        LEARNING NOTE: Mock mode is determined by three factors:
        1. Config explicitly says MOCK
        2. lgpio library is not installed
        3. Hardware initialization fails (set later in _init_hardware)

        WHY: Multiple fallback paths ensure the robot can always start,
        even without hardware. The show must go on.
        """
        if self.hardware_mode == HardwareMode.MOCK:
            return True
        if not _LGPIO_AVAILABLE:
            logger.warning(
                "🔧 lgpio not installed — servo driver running in MOCK mode. "
                "Install with: pip install lgpio"
            )
            return True
        return False

    # ─── Lifecycle ────────────────────────────────────────────────────

    async def start(self) -> None:
        """Initialize the PCA9685 and center all servos.

        LEARNING NOTE: On startup, we:
        1. Initialize the I2C connection to the PCA9685
        2. Set the PWM frequency to 50Hz (standard for hobby servos)
        3. Center all 18 servos to 90° (safe neutral position)
        4. Enable servo outputs

        WHY: Centering on startup ensures the robot starts in a known,
        stable position. If servos were left at arbitrary angles from
        a previous run, the robot could tip over immediately.
        """
        logger.info("🔧 Servo driver starting (mode: {})", "MOCK" if self._mock else "REAL")

        if not self._mock:
            await self._init_hardware()

        # Center all servos on startup (safe position)
        await self.center_all()
        self._enabled = True

        logger.info("✅ Servo driver started — all 18 servos centered")

    async def stop(self) -> None:
        """Stop the servo driver and disable all servos.

        LEARNING NOTE: On shutdown, we:
        1. Disable all PWM outputs (servos go limp)
        2. Close the I2C handle
        3. Release the lgpio chip

        WHY: Disabling servos on shutdown prevents them from holding
        position and draining battery. It also prevents the robot from
        being in an awkward pose when powered off.
        """
        logger.info("🔧 Servo driver stopping...")

        await self.disable_all()

        if self._i2c_handle is not None and self._chip is not None:
            try:
                lgpio.i2c_close(self._chip, self._i2c_handle)
            except Exception:
                pass
        self._i2c_handle = None
        self._chip = None

        logger.info("✅ Servo driver stopped")

    async def _init_hardware(self) -> None:
        """Initialize the PCA9685 chip over I2C using lgpio.

        LEARNING NOTE: lgpio provides direct access to the Pi's I2C
        peripheral. We open the I2C bus, configure the PCA9685 registers,
        and set the PWM frequency.

        The PCA9685 frequency formula:
            prescale = round(oscillator_freq / (4096 * desired_freq)) - 1
            prescale = round(25_000_000 / (4096 * 50)) - 1 ≈ 121

        WHY: lgpio is faster than Python I2C libraries because it's
        implemented in C. For real-time servo control at 50Hz, every
        microsecond counts.
        """
        try:
            # Open the GPIO chip and I2C bus
            # WHY: lgpio uses a chip handle model. gpiochip0 is the main
            # GPIO controller on the Pi 5.
            self._chip = lgpio.gpiochip_open(0)
            self._i2c_handle = lgpio.i2c_open(
                self._chip,
                self.config.i2c_bus,
                self.config.i2c_address,
                0,  # flags
            )

            # ── Initialize PCA9685 ──
            # Step 1: Put the chip to sleep to configure prescaler
            # WHY: The prescaler can only be changed in sleep mode
            self._write_register(PCA9685_MODE1, MODE1_SLEEP | MODE1_AI)

            # Step 2: Set the PWM frequency via prescaler
            prescale = self._calculate_prescaler(self._frequency)
            self._write_register(PCA9685_PRESCALE, prescale)

            # Step 3: Wake up the chip
            # WHY: Clearing the SLEEP bit and setting RESTART enables PWM output
            self._write_register(PCA9685_MODE1, MODE1_AI | MODE1_RESTART)

            # Small delay for oscillator to stabilize
            await asyncio.sleep(0.005)  # 5ms

            logger.info(
                "🔧 PCA9685 initialized at I2C bus {}, addr 0x{:02X}, freq={:.0f}Hz, prescale={}",
                self.config.i2c_bus, self.config.i2c_address, self._frequency, prescale,
            )

        except Exception as e:
            logger.error(f"Failed to initialize PCA9685: {e} — falling back to MOCK mode")
            self._mock = True
            self._i2c_handle = None
            self._chip = None

    # ─── PCA9685 Low-Level I2C ────────────────────────────────────────

    def _write_register(self, reg: int, value: int) -> None:
        """Write a byte to a PCA9685 register.

        LEARNING NOTE: This is the lowest-level hardware access. All
        higher-level operations (set_angle, set_angles) ultimately call
        this method to write PWM values to the PCA9685.

        WHY: Encapsulating I2C writes in a single method makes it easy
        to add error handling, logging, and mock mode support.

        Args:
            reg: Register address (0x00-0xFE).
            value: Byte value to write (0-255).
        """
        if self._mock or self._i2c_handle is None:
            return
        try:
            lgpio.i2c_write_byte_data(self._chip, self._i2c_handle, reg, value)
        except Exception as e:
            logger.error(f"I2C write error (reg 0x{reg:02X}): {e}")

    def _write_pwm(self, channel: int, on: int, off: int) -> None:
        """Write PWM on/off values for a specific channel.

        LEARNING NOTE: Each PCA9685 channel has 4 registers:
        - LEDn_ON_L:  On time low byte
        - LEDn_ON_H:  On time high byte
        - LEDn_OFF_L: Off time low byte
        - LEDn_OFF_H: Off time high byte

        The registers are at offsets: LED0_ON_L + 4*channel

        WHY: Writing all 4 bytes in a single I2C transaction (using
        auto-increment mode) is faster than 4 separate writes.

        Args:
            channel: PCA9685 channel (0-17).
            on: 12-bit value for PWM on time (0-4095).
            off: 12-bit value for PWM off time (0-4095).
        """
        if self._mock or self._i2c_handle is None:
            return
        try:
            reg = PCA9685_LED0_ON_L + 4 * channel
            data = [
                on & 0xFF,        # ON low byte
                (on >> 8) & 0x0F, # ON high byte (only 4 bits used)
                off & 0xFF,       # OFF low byte
                (off >> 8) & 0x0F, # OFF high byte (only 4 bits used)
            ]
            lgpio.i2c_write_device(self._chip, self._i2c_handle, bytes([reg] + data))
        except Exception as e:
            logger.error(f"PWM write error (ch {channel}): {e}")

    def _calculate_prescaler(self, freq_hz: float) -> int:
        """Calculate the PCA9685 prescaler value for a given PWM frequency.

        LEARNING NOTE: The formula is:
            prescale = round(oscillator_freq / (resolution * desired_freq)) - 1
            prescale = round(25,000,000 / (4096 * freq)) - 1

        The prescaler divides the 25MHz oscillator to get the desired
        PWM frequency. At 50Hz: prescale ≈ 121.

        WHY: The prescaler must be an integer between 3 and 255. Values
        outside this range are clamped.

        Args:
            freq_hz: Desired PWM frequency in Hz.

        Returns:
            Prescaler value (3-255).
        """
        prescale = round(OSCILLATOR_FREQ / (PWM_RESOLUTION * freq_hz)) - 1
        return max(3, min(255, prescale))

    # ─── Angle to Pulse Conversion ────────────────────────────────────

    def _angle_to_pulse(self, angle: float) -> int:
        """Convert a servo angle (0-180°) to a 12-bit PWM value.

        LEARNING NOTE: The mapping is linear:
            0°   → servo_min_pulse (150, ~500μs)
            90°  → servo_center_pulse (375, ~1500μs)
            180° → servo_max_pulse (600, ~2500μs)

        These values are for a standard 180° hobby servo. Some servos
        have different ranges — calibration offsets handle this.

        WHY: Linear interpolation is simple and works well for hobby
        servos. The relationship between pulse width and angle is
        approximately linear for most servos.

        Args:
            angle: Servo angle in degrees (0-180).

        Returns:
            12-bit PWM pulse value (0-4095).
        """
        # Clamp angle to valid range
        angle = max(0.0, min(180.0, angle))

        # Linear interpolation: angle → pulse
        pulse_range = self.config.servo_max_pulse - self.config.servo_min_pulse
        pulse = self.config.servo_min_pulse + (angle / 180.0) * pulse_range
        return int(round(pulse))

    # ─── Core Methods ─────────────────────────────────────────────────

    async def set_angle(self, channel: int, angle: float, apply_calibration: bool = True) -> None:
        """Set the angle of a single servo.

        LEARNING NOTE: This is the fundamental servo control method.
        All higher-level methods (set_angles, smooth_move, center_all)
        ultimately call this.

        The method:
        1. Validates the channel number
        2. Applies calibration offset (if enabled)
        3. Clamps angle to safe range
        4. Converts angle to PWM pulse
        5. Writes to PCA9685 (or logs in mock mode)

        WHY: Calibration offsets are critical. No two servos are exactly
        identical — manufacturing tolerances mean that 90° on one servo
        might be 88° on another. Offsets compensate for this.

        Args:
            channel: PCA9685 channel (0-17).
            angle: Target angle in degrees (0-180, 90=center).
            apply_calibration: If True, apply per-servo calibration offset.
        """
        if not 0 <= channel < 18:
            logger.error(f"Invalid servo channel: {channel} (must be 0-17)")
            return

        # Apply calibration offset if enabled
        if apply_calibration and channel < len(self.config.calibration_offsets):
            angle += self.config.calibration_offsets[channel]

        # Clamp to safe range
        angle = max(self.config.angle_min, min(self.config.angle_max, angle))

        # Track current angle for status queries and smooth transitions
        self._current_angles[channel] = angle

        if self._mock:
            # In mock mode, just log the angle change
            logger.debug(f"Servo[{channel:2d}] → {angle:6.1f}° (mock)")
            return

        # Convert angle to PWM pulse and write to PCA9685
        pulse = self._angle_to_pulse(angle)
        try:
            # Set PWM: ON at 0, OFF at pulse value
            # WHY: Starting ON at 0 and OFF at pulse gives a pulse
            # that starts at the beginning of each PWM cycle
            self._write_pwm(channel, 0, pulse)
            await asyncio.sleep(0)  # Yield to event loop
        except Exception as e:
            logger.error(f"Servo write error (ch {channel}): {e}")

    async def set_angles(self, angles: list[float], apply_calibration: bool = True) -> None:
        """Set angles for all 18 servos at once.

        LEARNING NOTE: This writes all 18 channels sequentially. I2C is
        a shared bus, so we can't write them truly simultaneously. However,
        the writes are fast enough (~1ms each) that the servos appear to
        move together.

        WHY: Setting all angles at once is essential for pose control.
        The kinematics module computes a full 18-angle pose, and we need
        to apply it atomically (or as close to atomic as possible).

        Args:
            angles: List of 18 angles (0-180 degrees, 90=center).
            apply_calibration: If True, apply per-servo offsets.
        """
        if len(angles) != 18:
            logger.error(f"Expected 18 angles, got {len(angles)}")
            return

        # Write all angles sequentially
        # WHY: I2C is a shared bus — we must write one channel at a time
        for ch, angle in enumerate(angles):
            await self.set_angle(ch, angle, apply_calibration)

    async def center_all(self) -> None:
        """Center all 18 servos to 90° (neutral position).

        LEARNING NOTE: The center position (90°) is the safe default.
        All legs should be in a natural standing pose when centered.
        Calibration offsets are NOT applied during centering — we want
        the raw 90° position.

        WHY: Centering without calibration gives a known reference point.
        Calibration offsets are applied during normal operation to
        compensate for individual servo variations.
        """
        await self.set_angles([90.0] * 18, apply_calibration=False)
        logger.info("🔧 All servos centered to 90°")

    async def disable_all(self) -> None:
        """Disable all servo outputs (turn off PWM signals).

        LEARNING NOTE: This makes the servos go limp — they won't hold
        position. Used for emergency stop and shutdown. The servos will
        not resist external forces when disabled.

        WHY: Disabling servos is the safest state. If the robot is
        picked up or falls, limp servos won't fight back and potentially
        cause injury or damage.
        """
        self._enabled = False

        if self._mock:
            logger.info("🔧 All servos disabled (mock)")
            return

        try:
            # Set all PWM outputs to 0 (no pulse = servo disabled)
            for ch in range(18):
                self._write_pwm(ch, 0, 0)
            logger.info("🔧 All servos disabled (PWM off)")
        except Exception as e:
            logger.error(f"Error disabling servos: {e}")

    # ─── Smooth Motion ────────────────────────────────────────────────

    async def smooth_move(
        self,
        target_angles: list[float],
        duration: float = 1.0,
        steps: int = 50,
    ) -> None:
        """Smoothly transition from current angles to target angles.

        LEARNING NOTE: Smooth motion is achieved through interpolation
        with cosine easing. Cosine easing provides natural-looking
        acceleration and deceleration:
        - Starts slow (ease in)
        - Speeds up in the middle
        - Slows down at the end (ease out)

        The easing formula:
            eased = 0.5 * (1 - cos(π * progress))

        WHY: Linear interpolation looks robotic. Cosine easing mimics
        natural biological motion — muscles accelerate and decelerate
        smoothly, not instantly.

        Args:
            target_angles: List of 18 target angles (0-180 degrees).
            duration: Transition duration in seconds.
            steps: Number of interpolation steps (more = smoother but
                   more CPU usage).
        """
        if len(target_angles) != 18:
            logger.error(f"Expected 18 angles, got {len(target_angles)}")
            return

        start_angles = list(self._current_angles)
        step_delay = duration / steps

        for i in range(1, steps + 1):
            # Progress from 0.0 to 1.0
            progress = i / steps

            # Cosine easing: smooth acceleration and deceleration
            # WHY: cos(π * progress) goes from 1 to -1, so:
            #   0.5 * (1 - cos(π * 0)) = 0.0  (start)
            #   0.5 * (1 - cos(π * 0.5)) = 0.5 (middle)
            #   0.5 * (1 - cos(π * 1.0)) = 1.0 (end)
            eased = 0.5 * (1.0 - math.cos(math.pi * progress))

            # Interpolate each servo angle
            interpolated = [
                start + (target - start) * eased
                for start, target in zip(start_angles, target_angles)
            ]

            await self.set_angles(interpolated, apply_calibration=True)
            await asyncio.sleep(step_delay)

    # ─── Leg-Specific Methods ─────────────────────────────────────────

    def get_leg_channels(self, leg_index: int) -> list[int]:
        """Get the PCA9685 channels for a specific leg.

        LEARNING NOTE: Each leg has 3 channels: [coxa, femur, tibia].
        Leg 0 = Front-Left, Leg 5 = Front-Right.

        WHY: Higher-level code (kinematics, gait engine) works with legs,
        not individual channels. This method provides the mapping.

        Args:
            leg_index: Leg number (0-5).

        Returns:
            List of 3 channel numbers [coxa, femur, tibia].
        """
        if not 0 <= leg_index < 6:
            logger.error(f"Invalid leg index: {leg_index}")
            return []
        return self.LEG_CHANNELS[leg_index]

    async def set_leg_angles(self, leg_index: int, coxa: float, femur: float, tibia: float) -> None:
        """Set all three joints of a single leg.

        LEARNING NOTE: This is a convenience method for kinematics code.
        Instead of manually mapping leg→channels, the caller just provides
        leg index and joint angles.

        WHY: Kinematics computes per-leg angles. This method handles the
        channel mapping, keeping the kinematics code clean.

        Args:
            leg_index: Leg number (0-5).
            coxa: Coxa joint angle (horizontal rotation).
            femur: Femur joint angle (vertical at hip).
            tibia: Tibia joint angle (vertical at knee).
        """
        channels = self.get_leg_channels(leg_index)
        if not channels:
            return
        await self.set_angle(channels[self.COXA], coxa)
        await self.set_angle(channels[self.FEMUR], femur)
        await self.set_angle(channels[self.TIBIA], tibia)

    # ─── Status ────────────────────────────────────────────────────────

    def get_current_angles(self) -> list[float]:
        """Get the current angle of all 18 servos.

        LEARNING NOTE: This returns the tracked angles, not actual
        hardware positions. In mock mode, these are the last set values.
        In real mode, these are the last written values (servos may not
        have reached them yet due to mechanical latency).

        WHY: For most purposes, the commanded angle is sufficient.
        Reading actual servo position would require potentiometer
        feedback, which hobby servos don't provide.

        Returns:
            List of 18 current angles in degrees.
        """
        return list(self._current_angles)

    def get_status(self) -> dict[str, Any]:
        """Get driver status for dashboard/monitoring.

        Returns:
            Dict with driver status information.
        """
        return {
            "enabled": self._enabled,
            "mock_mode": self._mock,
            "channels": 18,
            "current_angles": [round(a, 1) for a in self._current_angles],
            "i2c_address": f"0x{self.config.i2c_address:02X}",
            "pwm_frequency": self._frequency,
            "legs": 6,
            "joints_per_leg": 3,
        }
