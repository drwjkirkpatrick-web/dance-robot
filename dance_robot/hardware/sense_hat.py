# sense_hat.py — Sense HAT (B) integration for Dance Robot
#
# The Sense HAT (B) is an all-in-one sensor board for Raspberry Pi.
# It includes:
#   - ICM20948: 9-DOF IMU (3-axis accelerometer + gyroscope + magnetometer)
#   - LPS25HB: Pressure and temperature sensor
#   - HTS221: Humidity and temperature sensor
#   - 8×8 RGB LED matrix (64 individually addressable LEDs)
#   - 5-button joystick (up, down, left, right, click)
#
# LEARNING NOTE: The Sense HAT (B) is an upgrade from the original Sense HAT.
# The (B) version uses the ICM20948 instead of the older LSM9DS1, providing
# better accuracy and lower noise. The magnetometer enables absolute yaw
# (heading) estimation, which the 6-DOF IMUs can't provide.
#
# WHY: The Sense HAT gives us orientation, environmental data, a display,
# and user input in a single HAT. For a dance robot, this means we can:
# - Know which direction the robot is facing (magnetometer yaw)
# - Detect if the robot is tilting (accelerometer)
# - Show dance patterns on the LED matrix
# - Accept simple commands via joystick
# - Monitor temperature to prevent overheating during intense dances
#
# Mock mode: Generates realistic simulated sensor data and logs LED
# matrix operations instead of writing to hardware.
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import asyncio
import math
import time
from enum import Enum, auto
from typing import Any

from loguru import logger

from dance_robot.config import HardwareMode, SenseHATConfig, get_config
from dance_robot.event_bus import Event, EventType, get_event_bus

# ─── Mock-safe hardware import ──────────────────────────────────────────
#
# LEARNING NOTE: The Sense HAT library (sense-hat) provides a high-level
# Python API. Under the hood, it uses the RTIMULib for sensor fusion and
# direct framebuffer access for the LED matrix.
#
# WHY: We try/except the import so the module works on any machine.
# In mock mode, we generate simulated sensor data.

try:
    from sense_hat import SenseHat as _SenseHatHW  # type: ignore[import-untyped]
    _SENSE_HAT_AVAILABLE = True
except ImportError:
    _SENSE_HAT_AVAILABLE = False
    logger.info("📐 sense-hat library not available — Sense HAT will use mock mode")


# ─── Joystick Direction Enum ───────────────────────────────────────────


class JoystickDirection(Enum):
    """Joystick direction enum.

    LEARNING NOTE: The Sense HAT joystick is a 5-way switch:
    UP, DOWN, LEFT, RIGHT, and CLICK (press). NONE means no button
    is currently pressed.

    WHY: An enum is safer than raw strings. It prevents typos and
    enables IDE autocompletion.
    """
    UP = auto()
    DOWN = auto()
    LEFT = auto()
    RIGHT = auto()
    CLICK = auto()
    NONE = auto()


# ─── Gesture Types ─────────────────────────────────────────────────────


class GestureType(Enum):
    """Gesture types detected from IMU data.

    LEARNING NOTE: Gestures are detected by analyzing IMU data patterns:
    - SHAKE: Rapid back-and-forth acceleration
    - DOUBLE_TAP: Two quick acceleration spikes
    - TILT_FORWARD: Sustained pitch forward
    - TILT_BACK: Sustained pitch backward
    - TILT_LEFT: Sustained roll left
    - TILT_RIGHT: Sustained roll right

    WHY: Gestures provide a natural way to interact with the robot.
    Shaking the robot could trigger an emergency stop. Tilting could
    change dance direction.
    """
    SHAKE = auto()
    DOUBLE_TAP = auto()
    TILT_FORWARD = auto()
    TILT_BACK = auto()
    TILT_LEFT = auto()
    TILT_RIGHT = auto()


class SenseHAT:
    """Sense HAT (B) sensor and display module.

    Provides:
    - 9-DOF orientation (roll, pitch, yaw) via ICM20948
    - Acceleration, gyroscope, magnetic field readings
    - Temperature, humidity, pressure from environmental sensors
    - 8×8 RGB LED matrix control
    - 5-button joystick input
    - Gesture detection (shake, double-tap, tilt)

    Events published:
    - SENSE_HAT_GESTURE: When a gesture is detected
    - SENSE_HAT_ENVIRONMENTAL: Periodic environmental readings
    - IMU_DATA: Orientation and raw sensor data (for safety governor)

    LEARNING NOTE: The Sense HAT's LED matrix is a powerful visual output.
    During dances, it can display:
    - Beat-synchronized patterns (pulsing with the music)
    - Dance move names as scrolling text
    - Emoji-like expressions (happy, thinking, warning)
    - Direction arrows for navigation

    WHY: The LED matrix is the robot's "face." It communicates the robot's
    state and personality to humans without needing a separate display.
    """

    def __init__(self, config: SenseHATConfig | None = None):
        """Initialize the Sense HAT module.

        Args:
            config: Sense HAT configuration. If None, loads from global config.
        """
        cfg = get_config()
        self.config: SenseHATConfig = config or cfg.sense_hat
        self.hardware_mode: HardwareMode = cfg.hardware_mode
        self.bus = get_event_bus()

        # Hardware handle
        self._sense: Any = None

        # Determine mock mode
        self._mock: bool = self._should_use_mock()

        # Sensor state
        self._roll: float = 0.0
        self._pitch: float = 0.0
        self._yaw: float = 0.0
        self._accel: tuple[float, float, float] = (0.0, 0.0, 9.81)
        self._gyro: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._mag: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._temperature: float = 25.0
        self._humidity: float = 50.0
        self._pressure: float = 1013.25

        # LED matrix state (8×8 RGB)
        self._led_matrix: list[list[tuple[int, int, int]]] = [
            [(0, 0, 0) for _ in range(8)] for _ in range(8)
        ]

        # Joystick state
        self._joystick_direction: JoystickDirection = JoystickDirection.NONE

        # Gesture detection state
        self._last_accel: tuple[float, float, float] = (0.0, 0.0, 9.81)
        self._accel_history: list[tuple[float, float, float]] = []
        self._last_tap_time: float = 0.0

        # Background tasks
        self._imu_task: asyncio.Task | None = None
        self._environmental_task: asyncio.Task | None = None
        self._joystick_task: asyncio.Task | None = None
        self._gesture_task: asyncio.Task | None = None

        # Mock mode simulation time
        self._mock_time: float = 0.0

        logger.info(
            "📐 Sense HAT initialized (mode: {}, IMU: {}, LED: {}, joystick: {})",
            "MOCK" if self._mock else "REAL",
            self.config.imu_enabled,
            self.config.led_matrix_enabled,
            self.config.joystick_enabled,
        )

    def _should_use_mock(self) -> bool:
        """Determine whether to use mock mode."""
        if self.hardware_mode == HardwareMode.MOCK:
            return True
        if not _SENSE_HAT_AVAILABLE:
            logger.warning(
                "📐 sense-hat library not installed — Sense HAT running in MOCK mode. "
                "Install with: pip install sense-hat"
            )
            return True
        return False

    # ─── Lifecycle ────────────────────────────────────────────────────

    async def start(self) -> None:
        """Start all Sense HAT subsystems.

        LEARNING NOTE: Each subsystem (IMU, environmental, joystick, gestures)
        runs in its own asyncio task. This allows different sample rates —
        IMU at 50Hz, environmental at 1Hz, joystick at 10Hz.

        WHY: Different sensors need different update rates. The IMU needs
        high frequency for orientation tracking. Environmental sensors
        change slowly and can be polled less often.
        """
        logger.info("📐 Sense HAT starting (mode: {})", "MOCK" if self._mock else "REAL")

        if not self._mock:
            await self._init_hardware()

        # Start sensor polling tasks
        if self.config.imu_enabled:
            self._imu_task = asyncio.create_task(self._imu_loop())

        if self.config.environmental_enabled:
            self._environmental_task = asyncio.create_task(self._environmental_loop())

        if self.config.joystick_enabled:
            self._joystick_task = asyncio.create_task(self._joystick_loop())

        if self.config.gesture_detection_enabled:
            self._gesture_task = asyncio.create_task(self._gesture_loop())

        # Clear LEDs on startup
        await self.clear_leds()

        logger.info("✅ Sense HAT started")

    async def stop(self) -> None:
        """Stop all Sense HAT subsystems."""
        logger.info("📐 Sense HAT stopping...")

        # Cancel all background tasks
        for task in [self._imu_task, self._environmental_task,
                      self._joystick_task, self._gesture_task]:
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        # Clear LEDs on shutdown
        await self.clear_leds()

        self._sense = None
        logger.info("✅ Sense HAT stopped")

    async def _init_hardware(self) -> None:
        """Initialize the real Sense HAT hardware."""
        try:
            self._sense = _SenseHatHW()

            # Configure LED rotation and brightness
            self._sense.set_rotation(self.config.led_rotation)
            self._sense.low_light = self.config.led_brightness < 0.5

            logger.info("📐 Sense HAT (B) hardware initialized")
        except Exception as e:
            logger.error(f"Failed to initialize Sense HAT: {e} — falling back to MOCK mode")
            self._mock = True
            self._sense = None

    # ─── IMU Methods ──────────────────────────────────────────────────

    async def _imu_loop(self) -> None:
        """Poll IMU at configured sample rate and publish events.

        LEARNING NOTE: The Sense HAT library provides fused orientation
        (roll, pitch, yaw) using its internal sensor fusion algorithm.
        We also read raw accelerometer, gyroscope, and magnetometer data.

        WHY: Fused orientation is more accurate than raw sensor data for
        most purposes. The internal fusion handles drift compensation
        and noise filtering automatically.
        """
        interval = 1.0 / self.config.imu_sample_rate_hz

        while True:
            try:
                if self._mock:
                    orientation, accel, gyro, mag = self._generate_mock_imu()
                else:
                    orientation = self._sense.get_orientation()
                    accel = self._sense.get_accelerometer_raw()
                    gyro = self._sense.get_gyroscope_raw()
                    mag = self._sense.get_compass_raw()

                # Update state
                self._roll = orientation.get("roll", 0.0)
                self._pitch = orientation.get("pitch", 0.0)
                self._yaw = orientation.get("yaw", 0.0)
                self._accel = (
                    accel.get("x", 0.0),
                    accel.get("y", 0.0),
                    accel.get("z", 0.0),
                )
                self._gyro = (
                    gyro.get("x", 0.0),
                    gyro.get("y", 0.0),
                    gyro.get("z", 0.0),
                )
                self._mag = (
                    mag.get("x", 0.0),
                    mag.get("y", 0.0),
                    mag.get("z", 0.0),
                )

                # Publish IMU_DATA event for safety governor and other modules
                await self.bus.publish(Event(
                    type=EventType.IMU_DATA,
                    data={
                        "orientation": {
                            "roll": round(self._roll, 2),
                            "pitch": round(self._pitch, 2),
                            "yaw": round(self._yaw, 2),
                        },
                        "acceleration": {
                            "x": round(self._accel[0], 3),
                            "y": round(self._accel[1], 3),
                            "z": round(self._accel[2], 3),
                        },
                        "gyroscope": {
                            "x": round(self._gyro[0], 3),
                            "y": round(self._gyro[1], 3),
                            "z": round(self._gyro[2], 3),
                        },
                        "magnetic": {
                            "x": round(self._mag[0], 3),
                            "y": round(self._mag[1], 3),
                            "z": round(self._mag[2], 3),
                        },
                        "tilt_degrees": round(
                            math.sqrt(self._roll ** 2 + self._pitch ** 2), 2
                        ),
                        "timestamp": time.time(),
                    },
                    source="sense_hat",
                ))

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"IMU loop error: {e}")

            await asyncio.sleep(interval)

    def _generate_mock_imu(self) -> tuple[
        dict[str, float],
        dict[str, float],
        dict[str, float],
        dict[str, float],
    ]:
        """Generate simulated IMU data for mock mode.

        LEARNING NOTE: Mock data simulates a robot gently swaying while
        dancing. The orientation oscillates sinusoidally, acceleration
        includes gravity (9.81 on Z), and gyroscope shows small angular
        velocities.

        WHY: Realistic mock data lets us test orientation-dependent
        features (tilt detection, dance pose adjustment) without hardware.
        """
        t = self._mock_time
        self._mock_time += 1.0 / self.config.imu_sample_rate_hz

        # Simulate gentle dance sway
        roll = 5.0 * math.sin(2 * math.pi * 0.5 * t)   # 0.5 Hz sway
        pitch = 3.0 * math.sin(2 * math.pi * 0.7 * t)   # 0.7 Hz sway
        yaw = 2.0 * math.sin(2 * math.pi * 0.3 * t)     # Slow rotation

        # Acceleration: gravity on Z + small dance vibrations
        accel_x = 0.5 * math.sin(2 * math.pi * 1.5 * t)
        accel_y = 0.5 * math.sin(2 * math.pi * 1.0 * t)
        accel_z = 9.81 + 0.3 * math.sin(2 * math.pi * 2.0 * t)

        # Gyroscope: small angular velocities
        gyro_x = 0.05 * math.sin(2 * math.pi * 1.5 * t)
        gyro_y = 0.05 * math.cos(2 * math.pi * 1.0 * t)
        gyro_z = 0.02 * math.sin(2 * math.pi * 0.5 * t)

        # Magnetometer: simulated Earth field (~50 μT)
        mag_x = 20.0 + 2.0 * math.sin(2 * math.pi * 0.1 * t)
        mag_y = 30.0 + 2.0 * math.cos(2 * math.pi * 0.1 * t)
        mag_z = 40.0

        return (
            {"roll": roll, "pitch": pitch, "yaw": yaw},
            {"x": accel_x, "y": accel_y, "z": accel_z},
            {"x": gyro_x, "y": gyro_y, "z": gyro_z},
            {"x": mag_x, "y": mag_y, "z": mag_z},
        )

    def get_orientation(self) -> dict[str, float]:
        """Get current orientation (roll, pitch, yaw) in degrees.

        LEARNING NOTE: Roll is rotation around the X axis (left-right tilt).
        Pitch is rotation around the Y axis (forward-back tilt).
        Yaw is rotation around the Z axis (compass heading).

        WHY: Orientation is the most important sensor reading for a dance
        robot. It tells us if the robot is level, which direction it's
        facing, and whether it's about to tip over.

        Returns:
            Dict with roll, pitch, yaw in degrees.
        """
        return {
            "roll": round(self._roll, 2),
            "pitch": round(self._pitch, 2),
            "yaw": round(self._yaw, 2),
        }

    def get_acceleration(self) -> dict[str, float]:
        """Get raw accelerometer readings in Gs.

        Returns:
            Dict with x, y, z acceleration in Gs.
        """
        return {
            "x": round(self._accel[0], 3),
            "y": round(self._accel[1], 3),
            "z": round(self._accel[2], 3),
        }

    def get_gyroscope(self) -> dict[str, float]:
        """Get raw gyroscope readings in radians/second.

        Returns:
            Dict with x, y, z angular velocity in rad/s.
        """
        return {
            "x": round(self._gyro[0], 3),
            "y": round(self._gyro[1], 3),
            "z": round(self._gyro[2], 3),
        }

    def get_magnetic(self) -> dict[str, float]:
        """Get raw magnetometer readings in microteslas.

        Returns:
            Dict with x, y, z magnetic field in μT.
        """
        return {
            "x": round(self._mag[0], 3),
            "y": round(self._mag[1], 3),
            "z": round(self._mag[2], 3),
        }

    # ─── Environmental Sensor Methods ─────────────────────────────────

    async def _environmental_loop(self) -> None:
        """Poll environmental sensors and publish events.

        LEARNING NOTE: Environmental sensors (temperature, humidity,
        pressure) change slowly. We poll them at 1Hz — fast enough
        to detect trends, slow enough to not waste CPU.

        WHY: Temperature monitoring is critical during dance performances.
        The Pi 5 and servos generate heat. If the enclosure temperature
        rises too high, we need to reduce dance intensity or pause.
        """
        interval = 1.0 / self.config.environmental_sample_rate_hz

        while True:
            try:
                if self._mock:
                    temp, humidity, pressure = self._generate_mock_environmental()
                else:
                    # Sense HAT temperature includes CPU heat — we round it
                    temp = round(self._sense.get_temperature(), 1)
                    humidity = round(self._sense.get_humidity(), 1)
                    pressure = round(self._sense.get_pressure(), 1)

                self._temperature = temp
                self._humidity = humidity
                self._pressure = pressure

                # Publish environmental data
                await self.bus.publish(Event(
                    type=EventType.SENSE_HAT_ENVIRONMENTAL,
                    data={
                        "temperature_c": temp,
                        "humidity_pct": humidity,
                        "pressure_hpa": pressure,
                        "timestamp": time.time(),
                    },
                    source="sense_hat",
                ))

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Environmental loop error: {e}")

            await asyncio.sleep(interval)

    def _generate_mock_environmental(self) -> tuple[float, float, float]:
        """Generate simulated environmental data."""
        t = self._mock_time
        # Simulate room temperature with small variations
        temp = 25.0 + 1.0 * math.sin(2 * math.pi * 0.001 * t)
        humidity = 50.0 + 5.0 * math.sin(2 * math.pi * 0.0005 * t)
        pressure = 1013.25 + 2.0 * math.sin(2 * math.pi * 0.0001 * t)
        return temp, humidity, pressure

    def get_temperature(self) -> float:
        """Get current temperature in Celsius.

        LEARNING NOTE: The Sense HAT temperature sensor is affected by
        CPU heat. The reading is typically 5-10°C higher than ambient.
        For accurate ambient temperature, use the pressure sensor's
        temperature (less affected by CPU).

        WHY: We use this for thermal monitoring, not weather reporting.
        The elevated reading actually helps — it reflects the temperature
        inside the enclosure, which is what matters for component safety.
        """
        return round(self._temperature, 1)

    def get_humidity(self) -> float:
        """Get current relative humidity in percent."""
        return round(self._humidity, 1)

    def get_pressure(self) -> float:
        """Get current atmospheric pressure in hPa."""
        return round(self._pressure, 1)

    # ─── LED Matrix Methods ───────────────────────────────────────────

    async def set_led(self, x: int, y: int, r: int, g: int, b: int) -> None:
        """Set a single LED on the 8×8 matrix.

        LEARNING NOTE: The LED matrix coordinates are (0,0) at top-left,
        (7,7) at bottom-right. Colors are 0-255 for each channel.

        WHY: Individual LED control enables pixel-art animations,
        beat visualizations, and status indicators.

        Args:
            x: Column (0-7, left to right).
            y: Row (0-7, top to bottom).
            r, g, b: Color values (0-255).
        """
        if not (0 <= x < 8 and 0 <= y < 8):
            return

        # Clamp color values
        r = max(0, min(255, r))
        g = max(0, min(255, g))
        b = max(0, min(255, b))

        self._led_matrix[y][x] = (r, g, b)

        if self._mock:
            return

        try:
            self._sense.set_pixel(x, y, r, g, b)
        except Exception as e:
            logger.error(f"LED set error ({x},{y}): {e}")

    async def set_led_matrix(self, pixels: list[list[tuple[int, int, int]]]) -> None:
        """Set the entire 8×8 LED matrix at once.

        LEARNING NOTE: Setting the entire matrix at once is more efficient
        than individual set_led calls. The Sense HAT library can update
        all 64 LEDs in a single operation.

        WHY: For animations and beat visualizations, we need to update
        the entire matrix quickly. Individual LED updates would be too
        slow for smooth animation.

        Args:
            pixels: 8×8 list of (r, g, b) tuples.
        """
        if len(pixels) != 8 or any(len(row) != 8 for row in pixels):
            logger.error("LED matrix must be 8×8")
            return

        self._led_matrix = pixels

        if self._mock:
            return

        try:
            # Flatten the 8×8 matrix to a 64-element list
            flat = [pixels[y][x] for y in range(8) for x in range(8)]
            self._sense.set_pixels(flat)
        except Exception as e:
            logger.error(f"LED matrix set error: {e}")

    async def clear_leds(self) -> None:
        """Clear all LEDs (turn off the matrix).

        LEARNING NOTE: Clearing LEDs on shutdown and between animations
        prevents ghosting and saves power.

        WHY: A dark matrix is the "neutral" state. It clearly indicates
        that no animation is active.
        """
        self._led_matrix = [[(0, 0, 0) for _ in range(8)] for _ in range(8)]

        if self._mock:
            return

        try:
            self._sense.clear()
        except Exception as e:
            logger.error(f"LED clear error: {e}")

    async def show_letter(self, char: str, color: tuple[int, int, int] = (255, 255, 255)) -> None:
        """Display a single character on the LED matrix.

        LEARNING NOTE: The Sense HAT has built-in 8×8 pixel fonts for
        letters, numbers, and some symbols. This is useful for showing
        status codes (B for battery low, D for dancing, etc.).

        WHY: Single characters are the most compact way to convey
        information on an 8×8 display.

        Args:
            char: Single character to display.
            color: RGB color tuple (0-255 each).
        """
        if self._mock:
            logger.debug(f"LED: show_letter '{char}' color={color}")
            return

        try:
            self._sense.show_letter(char, text_colour=color)
        except Exception as e:
            logger.error(f"LED show_letter error: {e}")

    async def show_message(
        self,
        text: str,
        scroll_speed: float = 0.1,
        color: tuple[int, int, int] = (255, 255, 255),
    ) -> None:
        """Scroll a text message across the LED matrix.

        LEARNING NOTE: Text scrolling is the primary way to display
        information on the Sense HAT. The message scrolls right-to-left
        across the 8×8 matrix.

        WHY: For dance announcements, status messages, and interaction
        feedback, scrolling text is more informative than single characters.

        Args:
            text: Message to scroll.
            scroll_speed: Seconds between pixel shifts (lower = faster).
            color: RGB color tuple.
        """
        if self._mock:
            logger.debug(f"LED: show_message '{text}' speed={scroll_speed}")
            return

        try:
            self._sense.show_message(
                text,
                scroll_speed=scroll_speed,
                text_colour=color,
            )
        except Exception as e:
            logger.error(f"LED show_message error: {e}")

    # ─── Joystick Methods ─────────────────────────────────────────────

    async def _joystick_loop(self) -> None:
        """Poll joystick and detect button presses.

        LEARNING NOTE: The Sense HAT joystick events are:
        - "up", "down", "left", "right": directional presses
        - "middle": center click
        - "enter": same as middle (alias)
        - "held": long press on any direction

        WHY: The joystick provides simple user input without needing
        a keyboard or touchscreen. Useful for:
        - Starting/stopping dances
        - Navigating menus on the LED matrix
        - Emergency stop (long press)
        """
        interval = 1.0 / self.config.joystick_poll_rate_hz

        while True:
            try:
                if self._mock:
                    direction = JoystickDirection.NONE
                else:
                    events = self._sense.stick.get_events()
                    direction = JoystickDirection.NONE

                    if events:
                        event = events[0]
                        action = event.action
                        if action == "pressed":
                            direction_map = {
                                "up": JoystickDirection.UP,
                                "down": JoystickDirection.DOWN,
                                "left": JoystickDirection.LEFT,
                                "right": JoystickDirection.RIGHT,
                                "middle": JoystickDirection.CLICK,
                            }
                            direction = direction_map.get(event.direction, JoystickDirection.NONE)

                if direction != JoystickDirection.NONE:
                    self._joystick_direction = direction
                    # Publish gesture event for joystick input
                    await self.bus.publish(Event(
                        type=EventType.SENSE_HAT_GESTURE,
                        data={
                            "type": "joystick",
                            "direction": direction.name,
                            "timestamp": time.time(),
                        },
                        source="sense_hat",
                    ))
                    logger.debug(f"🕹️  Joystick: {direction.name}")

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Joystick loop error: {e}")

            await asyncio.sleep(interval)

    def get_joystick(self) -> JoystickDirection:
        """Get the current joystick direction.

        LEARNING NOTE: This returns the most recent joystick event.
        After reading, the direction resets to NONE. This prevents
        the same button press from being processed multiple times.

        WHY: Edge-triggered (not level-triggered) input prevents
        accidental repeated actions from holding a button.

        Returns:
            Current joystick direction, or NONE if no button pressed.
        """
        direction = self._joystick_direction
        self._joystick_direction = JoystickDirection.NONE
        return direction

    # ─── Gesture Detection ────────────────────────────────────────────

    async def _gesture_loop(self) -> None:
        """Detect gestures from IMU data.

        LEARNING NOTE: Gesture detection analyzes acceleration patterns:
        - SHAKE: Variance of acceleration exceeds threshold
        - DOUBLE_TAP: Two rapid acceleration spikes within 500ms
        - TILT: Sustained orientation beyond threshold for 1 second

        WHY: Gestures provide hands-free interaction. Shaking the robot
        to stop it is intuitive and doesn't require finding a button.
        """
        interval = 0.1  # Check 10 times per second

        # Gesture detection state
        tilt_start_time: float | None = None
        tilt_direction: str | None = None
        shake_window: list[float] = []

        while True:
            try:
                # Get current acceleration magnitude (minus gravity)
                accel_mag = math.sqrt(
                    self._accel[0] ** 2 + self._accel[1] ** 2 +
                    (self._accel[2] - 9.81) ** 2
                )

                # ── Shake detection ──
                # WHY: Shaking produces rapid acceleration changes.
                # We track the variance over a 1-second window.
                shake_window.append(accel_mag)
                if len(shake_window) > 10:  # 1 second at 10Hz
                    shake_window.pop(0)

                if len(shake_window) >= 5:
                    variance = sum((x - sum(shake_window) / len(shake_window)) ** 2
                                   for x in shake_window) / len(shake_window)
                    if variance > 2.0:  # High variance = shaking
                        await self._publish_gesture(GestureType.SHAKE)
                        shake_window.clear()

                # ── Double-tap detection ──
                # WHY: Two quick acceleration spikes within 500ms
                if accel_mag > 3.0:  # Significant tap
                    now = time.time()
                    if now - self._last_tap_time < 0.5:  # Within 500ms
                        await self._publish_gesture(GestureType.DOUBLE_TAP)
                        self._last_tap_time = 0.0  # Reset
                    else:
                        self._last_tap_time = now

                # ── Tilt detection ──
                # WHY: Sustained tilt beyond 30° for 1 second
                tilt_threshold = 30.0
                current_tilt = math.sqrt(self._roll ** 2 + self._pitch ** 2)

                if current_tilt > tilt_threshold:
                    if tilt_start_time is None:
                        tilt_start_time = time.time()
                        # Determine tilt direction
                        if abs(self._pitch) > abs(self._roll):
                            tilt_direction = "forward" if self._pitch > 0 else "back"
                        else:
                            tilt_direction = "right" if self._roll > 0 else "left"
                    elif time.time() - tilt_start_time > 1.0:
                        # Sustained for 1 second — publish gesture
                        gesture_map = {
                            "forward": GestureType.TILT_FORWARD,
                            "back": GestureType.TILT_BACK,
                            "left": GestureType.TILT_LEFT,
                            "right": GestureType.TILT_RIGHT,
                        }
                        gesture = gesture_map.get(tilt_direction)
                        if gesture:
                            await self._publish_gesture(gesture)
                        tilt_start_time = None
                else:
                    tilt_start_time = None

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Gesture loop error: {e}")

            await asyncio.sleep(interval)

    async def _publish_gesture(self, gesture: GestureType) -> None:
        """Publish a gesture event to the event bus.

        LEARNING NOTE: Gesture events are published as SENSE_HAT_GESTURE
        events. Other modules (safety, dance engine, cortex) can subscribe
        to these events and react accordingly.

        WHY: Decoupling gesture detection from gesture response keeps
        the code modular. The Sense HAT just detects gestures; other
        modules decide what to do about them.
        """
        await self.bus.publish(Event(
            type=EventType.SENSE_HAT_GESTURE,
            data={
                "gesture": gesture.name,
                "timestamp": time.time(),
            },
            source="sense_hat",
        ))
        logger.info(f"👋 Gesture detected: {gesture.name}")

    # ─── Status ────────────────────────────────────────────────────────

    def get_status(self) -> dict[str, Any]:
        """Get Sense HAT status for dashboard/monitoring.

        Returns:
            Dict with sensor readings and module status.
        """
        return {
            "mock_mode": self._mock,
            "orientation": self.get_orientation(),
            "acceleration": self.get_acceleration(),
            "gyroscope": self.get_gyroscope(),
            "magnetic": self.get_magnetic(),
            "temperature_c": self.get_temperature(),
            "humidity_pct": self.get_humidity(),
            "pressure_hpa": self.get_pressure(),
            "joystick": self._joystick_direction.name,
            "led_matrix_active": any(
                any(pixel != (0, 0, 0) for pixel in row)
                for row in self._led_matrix
            ),
        }
