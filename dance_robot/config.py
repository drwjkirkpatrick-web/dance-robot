# config.py — Central configuration for Dance Robot
#
# All subsystems read from this config. Environment variables override defaults.
# On the Pi, set DANCE_ROBOT_HARDWARE_MODE=real to enable real hardware.
# In dev/mock mode, everything runs with simulated hardware.
#
# LEARNING NOTE: Pydantic BaseSettings with env_prefix allows environment
# variables to override any config value. For example:
#   DANCE_ROBOT_HARDWARE_MODE=real
#   DANCE_ROBOT_SAFETY__LEVEL=adult
#   DANCE_ROBOT_SERVO__I2C_ADDRESS=0x41
#
# WHY: Centralized config means every module gets consistent settings.
# Environment variable overrides let us change behavior without editing
# code — critical for field deployment on the Pi where we can't easily
# edit files.
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# ─── Enums ─────────────────────────────────────────────────────────────


class HardwareMode(str, Enum):
    """Whether we're running on real Pi hardware or in simulation.

    LEARNING NOTE: Mock mode is essential for development. It lets us
    test the full pipeline (event bus, safety, kinematics, dance engine)
    on any machine without real servos or sensors. Every hardware module
    checks this enum and either talks to real I2C/GPIO or generates
    simulated data.

    WHY: Developing directly on the Pi is slow. Mock mode lets us iterate
    on a laptop, then deploy to the Pi for real-world testing.
    """
    REAL = "real"      # Real Raspberry Pi 5 + Sense HAT (B) + PCA9685
    MOCK = "mock"      # Development/simulation mode (no hardware needed)


class SafetyLevel(str, Enum):
    """Safety constraint levels for motion.

    LEARNING NOTE: These levels control how aggressively the robot moves.
    CHILD mode is extremely conservative — slow speeds, large safety buffers,
    limited joint ranges. EXPERT mode allows faster, more dynamic movement
    but requires operator awareness.

    WHY: A dance robot will be around people. Different contexts (classroom
    vs. stage performance) need different safety profiles. The safety
    governor enforces these limits on every motion command.
    """
    CHILD = "child"         # Most restrictive — very slow, tiny steps, big buffer
    ADULT = "adult"         # Moderate — normal dancing speed, safe distance
    EXPERT = "expert"       # Least restrictive — faster, smaller buffer
    DISABLED = "disabled"   # Safety off (maintenance only, NOT for interactive use)


class LLMMode(str, Enum):
    """Which LLM backend to use for the cortex.

    LEARNING NOTE: Ollama Cloud offloads LLM inference to a remote server,
    freeing Pi RAM for real-time control loops (servo PWM, sensor polling).
    Ollama Local runs the model directly on the Pi 5 — useful when offline
    but consumes significant RAM.

    WHY: The Pi 5 has 8GB RAM. Running a 3B parameter model locally uses
    ~2-3GB, leaving ~5GB for the OS, sensors, and motion control. Cloud
    mode frees all that RAM for real-time performance.
    """
    OLLAMA_CLOUD = "ollama_cloud"  # Remote Ollama API (default, frees Pi RAM)
    OLLAMA_LOCAL = "ollama_local"  # Local Ollama on Pi 5 (offline mode)


# ─── Subsystem Configs ─────────────────────────────────────────────────


class ServoConfig(BaseModel):
    """PCA9685 servo driver configuration for 18DOF hexapod.

    LEARNING NOTE: The PCA9685 is a 16-channel, 12-bit PWM controller.
    At 50Hz, one PWM cycle = 20ms = 4096 ticks. A standard hobby servo
    expects a pulse between 500μs (0°) and 2500μs (180°), which maps to
    12-bit values ~150-600.

    WHY: We use 18 channels (6 legs × 3 joints). The PCA9685 has 16
    channels natively, so we need to confirm the board supports 18 or
    uses two PCA9685 chips. The Adeept Robot HAT typically supports
    extended channel counts.
    """
    i2c_bus: int = Field(default=1, description="Pi 5 default I2C bus (/dev/i2c-1)")
    i2c_address: int = Field(default=0x40, description="PCA9685 default I2C address")
    pwm_frequency: float = Field(default=50.0, description="Hz — standard for hobby servos")
    servo_min_pulse: int = Field(default=150, description="12-bit min pulse (out of 4096) for 0°")
    servo_max_pulse: int = Field(default=600, description="12-bit max pulse for 180°")
    servo_center_pulse: int = Field(default=375, description="12-bit center pulse for 90°")

    # 6 legs × 3 joints each = 18 channels
    # Channel mapping: leg[joint] = channel number on PCA9685
    # Leg order: Front-Left, Mid-Left, Rear-Left, Rear-Right, Mid-Right, Front-Right
    # Joint order: coxa (horizontal), femur (vertical), tibia (vertical)
    leg_channels: list[list[int]] = Field(default=[
        [0, 1, 2],    # Leg 0: Front-Left  (coxa, femur, tibia)
        [3, 4, 5],    # Leg 1: Mid-Left
        [6, 7, 8],    # Leg 2: Rear-Left
        [9, 10, 11],  # Leg 3: Rear-Right
        [12, 13, 14], # Leg 4: Mid-Right
        [15, 16, 17], # Leg 5: Front-Right
    ], description="6 legs × 3 joints = 18 PCA9685 channels")

    # Servo calibration offsets (degrees to add/subtract per channel)
    # Populated during calibration — start at 0 for all
    calibration_offsets: list[float] = Field(
        default=[0.0] * 18,
        description="Per-servo calibration offsets in degrees"
    )

    # Safe angle range for each servo (degrees)
    # WHY: Physical servos have mechanical limits. Exceeding them can
    # strip gears or damage the robot frame.
    angle_min: float = Field(default=0.0, description="Minimum safe servo angle (degrees)")
    angle_max: float = Field(default=180.0, description="Maximum safe servo angle (degrees)")


class GaitConfig(BaseModel):
    """Hexapod gait parameters for walking and dancing.

    LEARNING NOTE: Hexapods have three main gait types:
    - Tripod: 3 legs on ground, 3 in air (fast, stable) — best for dancing
    - Wave: 1 leg moves at a time (slow, very stable) — good for slow dances
    - Ripple: 2 legs move at a time (medium speed) — transitional gait

    WHY: Different dance styles need different gaits. Fast African dances
    use tripod for stability during rapid footwork. Slow ceremonial dances
    use wave gait for smooth, flowing movement.
    """
    # Speed multipliers
    default_speed: float = Field(default=0.5, description="0.0=stopped, 1.0=max")
    max_speed: float = Field(default=0.8, description="Hard cap (safety)")

    # Step parameters
    step_height: float = Field(default=30.0, description="mm — how high legs lift")
    step_length: float = Field(default=60.0, description="mm — forward travel per step")
    step_duration: float = Field(default=1.2, description="seconds per step cycle")

    # Gait types
    tripod_gait: bool = Field(default=True, description="3-leg alternating (fast, stable)")
    wave_gait: bool = Field(default=True, description="1-leg at a time (slow, very stable)")
    ripple_gait: bool = Field(default=True, description="2-leg alternating (medium)")

    # Body height (mm above ground)
    body_height: float = Field(default=80.0, description="Default standing height")
    body_height_min: float = Field(default=40.0, description="Crouching (low dance moves)")
    body_height_max: float = Field(default=120.0, description="Standing tall (high poses)")

    # Turn parameters
    turn_radius: float = Field(default=200.0, description="mm — min turning radius")
    turn_speed: float = Field(default=0.3, description="Turn speed multiplier")

    # Dance-specific gait parameters
    # WHY: Dancing needs faster, more dynamic movement than walking
    dance_step_height: float = Field(default=50.0, description="mm — higher lifts for dance")
    dance_step_speed: float = Field(default=0.7, description="Faster steps for dance routines")
    dance_body_bounce: float = Field(default=10.0, description="mm — vertical bounce amplitude")


class SafetyConfig(BaseModel):
    """Human-interaction safety governor.

    This is the MOST important config in the system. It constrains all motion
    to be safe for humans nearby — especially children watching the robot dance.

    LEARNING NOTE: Safety is defense-in-depth. We don't rely on a single check.
    Instead, we have 8 independent checks that all must pass before any motion
    is allowed. If ANY check fails, motion is blocked or modified.

    WHY: A dancing hexapod has 18 metal-gear servos moving simultaneously.
    A malfunction could cause injury. The safety governor is the last line
    of defense between the AI's decisions and physical movement.
    """
    level: SafetyLevel = Field(default=SafetyLevel.CHILD, description="Safety constraint level")

    # Obstacle avoidance
    obstacle_stop_distance_cm: float = Field(default=30.0, description="Stop if object closer than this")
    obstacle_slow_distance_cm: float = Field(default=60.0, description="Slow down if object in this range")

    # Servo torque limiting (software-side)
    max_servo_angle_per_sec: float = Field(default=45.0, description="Max rotation speed (deg/s)")
    max_body_speed_ms: float = Field(default=0.3, description="Max body translation (m/s)")

    # Safe zones (degrees) — servos won't exceed these
    servo_safe_min: list[float] = Field(default=[-45.0] * 18, description="Min safe angle per servo")
    servo_safe_max: list[float] = Field(default=[45.0] * 18, description="Max safe angle per servo")

    # Emergency stop
    estop_enabled: bool = Field(default=True, description="Enable emergency stop functionality")
    estop_gpio_pin: int = Field(default=21, description="BCM 21 — physical e-stop button")

    # Tilt protection
    max_tilt_degrees: float = Field(default=30.0, description="Auto-stabilize if body tilts past this")

    # Temperature
    max_servo_temp_c: float = Field(default=70.0, description="Pause if servos too hot")

    # Battery
    min_battery_voltage: float = Field(default=6.0, description="Stop all motion if battery low")

    # Human detection
    human_detection_enabled: bool = Field(default=True, description="Use camera to detect humans and slow down")
    human_safe_distance_cm: float = Field(default=100.0, description="Maintain at least 1m from detected humans")

    # Force feedback (if equipped)
    force_feedback_enabled: bool = Field(default=False, description="Enable force feedback sensors")
    collision_force_threshold: float = Field(default=2.0, description="Newtons — collision detection threshold")

    # Dance-specific safety
    # WHY: Dance moves are more dynamic than walking. We need separate limits
    # for leg lift height, body rotation speed, and floor contact assurance.
    dance_max_leg_lift_deg: float = Field(default=60.0, description="Max leg lift angle during dance")
    dance_max_body_rotation_dps: float = Field(default=90.0, description="Max body rotation (deg/s) during dance")
    dance_min_floor_contact_legs: int = Field(default=3, description="Min legs on ground during dance")


class CameraConfig(BaseModel):
    """Pi Camera configuration for dance learning and safety.

    LEARNING NOTE: The camera serves dual purpose — it watches YouTube
    videos to learn dance moves (computer vision), AND it watches the
    environment for human safety (face/body detection).

    WHY: A single camera module handles both tasks, reducing hardware
    complexity. The framerate is split between dance learning (high-res
    analysis) and safety monitoring (lower-res, higher framerate).
    """
    resolution: tuple[int, int] = Field(default=(640, 480), description="Camera resolution")
    framerate: int = Field(default=30, description="Frames per second")

    # Computer vision for dance learning
    color_tracking_enabled: bool = Field(default=True, description="Track colored markers for pose estimation")
    object_detection_enabled: bool = Field(default=True, description="Detect objects in frame")
    face_detection_enabled: bool = Field(default=True, description="Face/person detection for safety")

    # Night vision
    night_mode: bool = Field(default=False, description="Enable IR night vision")

    # Video stream for web dashboard
    stream_quality: int = Field(default=70, description="JPEG quality (0-100)")
    stream_framerate: int = Field(default=15, description="FPS for web stream")

    # Dance learning specific
    # WHY: Learning from YouTube needs higher resolution to see human poses
    dance_learning_resolution: tuple[int, int] = Field(default=(1280, 720), description="HD for pose estimation")
    pose_estimation_model: str = Field(default="mediapipe", description="Pose estimation: mediapipe or openpose")


class IMUConfig(BaseModel):
    """ICM20948 9-DOF IMU configuration (Sense HAT B).

    LEARNING NOTE: The Sense HAT (B) uses the ICM20948 which is a 9-DOF
    IMU: 3-axis accelerometer + 3-axis gyroscope + 3-axis magnetometer.
    This is an upgrade from the MPU6050 (6-DOF) used in Weaver.

    WHY: The magnetometer gives us absolute yaw (heading) reference,
    which the MPU6050 lacks. This is critical for dance — we need to
    know which direction the robot is facing relative to the audience.
    """
    i2c_bus: int = Field(default=1, description="Pi 5 default I2C bus")
    i2c_address: int = Field(default=0x68, description="ICM20948 default I2C address")
    sample_rate_hz: float = Field(default=100.0, description="Sampling rate for IMU readings")

    # Calibration offsets (populated during calibration)
    accel_offset: list[float] = Field(default=[0.0, 0.0, 0.0], description="Accelerometer bias offsets")
    gyro_offset: list[float] = Field(default=[0.0, 0.0, 0.0], description="Gyroscope bias offsets")
    mag_offset: list[float] = Field(default=[0.0, 0.0, 0.0], description="Magnetometer hard-iron offsets")

    # Complementary filter coefficient (0-1)
    # Higher = trust gyroscope more, lower = trust accelerometer more
    complementary_alpha: float = Field(default=0.98, description="Filter coefficient for sensor fusion")

    # Madgwick filter parameters (for 9-DOF fusion)
    # WHY: With 9-DOF data, we can use the Madgwick filter which is more
    # accurate than complementary filtering for orientation estimation.
    use_madgwick: bool = Field(default=True, description="Use Madgwick AHRS filter for 9-DOF fusion")
    madgwick_beta: float = Field(default=0.1, description="Madgwick filter gain")


class UltrasonicConfig(BaseModel):
    """HC-SR04 ultrasonic range sensor configuration.

    LEARNING NOTE: Ultrasonic sensors measure distance by sending a sound
    pulse and timing the echo. They're cheap, reliable, and work in any
    lighting condition (unlike cameras). Perfect for obstacle detection.

    WHY: The robot needs to know if it's about to hit something (or someone).
    Ultrasonic gives us reliable distance measurements regardless of lighting.
    """
    trigger_pin: int = Field(default=23, description="BCM 23 — trigger pin")
    echo_pin: int = Field(default=24, description="BCM 24 — echo pin")
    max_distance_cm: float = Field(default=400.0, description="Sensor max range")
    sample_rate_hz: float = Field(default=10.0, description="How often to ping")

    # Multi-sample averaging for noise reduction
    samples_per_reading: int = Field(default=3, description="Take N readings, use median")
    timeout_seconds: float = Field(default=0.1, description="Per-reading timeout")


class BatteryConfig(BaseModel):
    """18650 battery pack monitoring configuration.

    LEARNING NOTE: The robot runs on 2× 18650 Li-ion cells in series
    (~7.4V nominal). We monitor voltage to prevent deep discharge which
    permanently damages Li-ion cells.

    WHY: Running out of battery mid-dance is embarrassing and potentially
    dangerous (servos go limp, robot collapses). We need early warning.
    """
    # ADC pin if using voltage divider, or I2C if using INA219
    monitor_type: str = Field(default="gpio", description="'gpio' (voltage divider) or 'ina219'")

    # GPIO voltage divider
    adc_pin: int = Field(default=0, description="MCP3008 channel 0 (if used)")

    # INA219 config
    ina219_address: int = Field(default=0x41, description="INA219 I2C address")
    ina219_bus: int = Field(default=1, description="INA219 I2C bus")

    # Battery specs (2× 18650 in series = ~7.4V nominal)
    cells: int = Field(default=2, description="Number of cells in series")
    nominal_voltage: float = Field(default=7.4, description="Nominal voltage")
    full_voltage: float = Field(default=8.4, description="2 × 4.2V (fully charged)")
    empty_voltage: float = Field(default=6.0, description="2 × 3.0V (fully discharged)")

    # Alerts
    low_battery_threshold: float = Field(default=6.8, description="Start warning below this voltage")
    critical_battery_threshold: float = Field(default=6.2, description="Stop motion below this voltage")


class OLEDConfig(BaseModel):
    """0.96" OLED display (SSD1306) configuration.

    LEARNING NOTE: The OLED shows real-time status: battery level, current
    dance, safety mode, and system health. It's the robot's "face" — the
    primary way to see what the robot is thinking without connecting to
    the web dashboard.

    WHY: In the field, you can't always have a laptop connected. The OLED
    gives instant visual feedback on the robot's state.
    """
    i2c_bus: int = Field(default=1, description="I2C bus")
    i2c_address: int = Field(default=0x3C, description="SSD1306 default I2C address")
    width: int = Field(default=128, description="Display width in pixels")
    height: int = Field(default=64, description="Display height in pixels")

    # What to show on the display
    show_status: bool = Field(default=True, description="Mode, battery, safety level")
    show_sensor_data: bool = Field(default=True, description="Distance, tilt")
    show_dance_info: bool = Field(default=True, description="Current dance, BPM, move name")
    update_rate_hz: float = Field(default=2.0, description="Display refresh rate")


class LEDConfig(BaseModel):
    """WS2812 RGB LED status indicators + Sense HAT 8×8 matrix.

    LEARNING NOTE: LEDs serve as both status indicators and part of the
    dance performance. The Sense HAT's 8×8 RGB matrix can display patterns,
    letters, and simple animations that sync with the dance.

    WHY: Visual feedback makes the robot more engaging. During a dance,
    the LED matrix can pulse with the beat, display the dance name, or
    show emoji-like expressions.
    """
    # External WS2812 LEDs
    led_count: int = Field(default=2, description="Number of external WS2812 LEDs")
    gpio_pin: int = Field(default=12, description="BCM 12 (PWM0) for WS2812")
    brightness: float = Field(default=0.3, description="0.0-1.0 (keep dim for safety)")

    # Color meanings (RGB tuples)
    color_idle: list[int] = Field(default=[0, 0, 255], description="Blue — idle/ready")
    color_moving: list[int] = Field(default=[0, 255, 0], description="Green — moving/dancing")
    color_warning: list[int] = Field(default=[255, 100, 0], description="Orange — warning")
    color_danger: list[int] = Field(default=[255, 0, 0], description="Red — danger/estop")
    color_thinking: list[int] = Field(default=[128, 0, 255], description="Purple — LLM thinking")
    color_error: list[int] = Field(default=[255, 0, 0], description="Red blink — error")

    # Sense HAT LED matrix
    sense_hat_matrix_enabled: bool = Field(default=True, description="Use Sense HAT 8×8 matrix")
    sense_hat_brightness: float = Field(default=0.5, description="Sense HAT LED brightness (0-1)")


class VoiceConfig(BaseModel):
    """Voice pipeline: STT (Whisper) + TTS configuration.

    LEARNING NOTE: The voice pipeline lets the robot hear commands and
    respond verbally. STT (Speech-to-Text) converts spoken words to text
    using Whisper. TTS (Text-to-Speech) converts robot responses to speech.

    WHY: Voice interaction makes the robot feel alive. During a dance
    performance, the robot can announce moves, respond to audience requests,
    and provide safety warnings verbally.
    """
    stt_enabled: bool = Field(default=True, description="Enable speech-to-text")
    stt_provider: str = Field(default="local", description="'local' (faster-whisper), 'groq', or 'openai'")
    stt_model: str = Field(default="base", description="Whisper model: tiny/base/small/medium")
    stt_language: str = Field(default="en", description="Language code for STT")
    stt_timeout_seconds: float = Field(default=5.0, description="Max silence before stopping")

    tts_enabled: bool = Field(default=True, description="Enable text-to-speech")
    tts_provider: str = Field(default="edge", description="'edge' (free), 'openai', or 'elevenlabs'")
    tts_voice: str = Field(default="en-US-AriaNeural", description="Edge TTS voice name")

    # Wake word detection (simple energy-based, no external dependency)
    wake_word_enabled: bool = Field(default=True, description="Enable wake word detection")
    wake_word_energy_threshold: float = Field(default=500.0, description="RMS energy to trigger")
    wake_word_cooldown_seconds: float = Field(default=2.0, description="Min time between triggers")


class CortexConfig(BaseModel):
    """LLM brain (cortex) configuration for dance decision-making.

    LEARNING NOTE: The cortex is the "brain" — it decides what dance to do,
    evaluates dance quality, and learns new moves. It uses an LLM (via
    Ollama) to reason about dance choreography.

    WHY: An LLM can understand natural language dance descriptions ("do a
    slow Zulu dance"), reason about which moves flow together, and generate
    creative choreography. Rule-based systems can't match this flexibility.
    """
    mode: LLMMode = Field(default=LLMMode.OLLAMA_CLOUD, description="LLM backend mode")

    # Ollama Cloud (remote API)
    cloud_base_url: str = Field(default="https://api.ollama.cloud", description="Remote Ollama API URL")
    cloud_model: str = Field(default="llama3.2:3b", description="Model for cloud inference")
    cloud_api_key: str = Field(default="", description="Set via DANCE_ROBOT_CORTEX__CLOUD_API_KEY")
    cloud_timeout_seconds: float = Field(default=30.0, description="Cloud API timeout")

    # Ollama Local (on Pi 5)
    local_base_url: str = Field(default="http://localhost:11434", description="Local Ollama URL")
    local_model: str = Field(default="llama3.2:3b", description="Model for local inference")
    local_timeout_seconds: float = Field(default=60.0, description="Local inference timeout (slower on Pi)")

    # Decision making
    decision_interval_seconds: float = Field(default=0.5, description="How often cortex evaluates situation")
    max_context_messages: int = Field(default=20, description="Rolling context window size")

    # Intent classification
    intent_confidence_threshold: float = Field(default=0.7, description="Min confidence for intent classification")

    # Fallback: if LLM is unavailable, use rule-based behavior
    fallback_to_rules: bool = Field(default=True, description="Fall back to rule-based if LLM unavailable")


class WebConfig(BaseModel):
    """FastAPI web dashboard configuration.

    LEARNING NOTE: The web dashboard provides a real-time view of the robot's
    state: sensor readings, current dance, servo angles, safety status, and
    a live camera feed. It communicates via WebSocket for low-latency updates.

    WHY: A web dashboard lets you monitor and control the robot from any
    device on the same network — phone, tablet, or laptop. No special app needed.
    """
    host: str = Field(default="0.0.0.0", description="Listen on all interfaces (Pi on LAN)")
    port: int = Field(default=8080, description="Web server port")

    # WebSocket settings
    ws_ping_interval: float = Field(default=10.0, description="WebSocket ping interval (seconds)")
    ws_ping_timeout: float = Field(default=20.0, description="WebSocket ping timeout (seconds)")

    # Authentication (simple token for now)
    auth_enabled: bool = Field(default=False, description="Enable authentication")
    auth_token: str = Field(default="", description="Set via DANCE_ROBOT_WEB__AUTH_TOKEN")

    # Static files
    static_dir: str = Field(default="static/dashboard", description="Static files directory")

    # CORS
    cors_origins: list[str] = Field(default=["*"], description="CORS allowed origins")


class ThermalConfig(BaseModel):
    """Pi 5 thermal monitoring configuration.

    LEARNING NOTE: The Pi 5 can throttle CPU frequency when hot. If the
    robot is dancing (heavy servo PWM + sensor polling + LLM inference),
    temperatures can spike. We monitor and react before throttling kicks in.

    WHY: Thermal throttling during a dance performance would cause jerky
    motion as servo updates get delayed. We'd rather gracefully reduce
    dance intensity than have the Pi suddenly slow down.
    """
    enabled: bool = Field(default=True, description="Enable thermal monitoring")
    sample_rate_hz: float = Field(default=1.0, description="Check temp every second")

    # Thermal throttling thresholds (°C)
    warning_temp: float = Field(default=75.0, description="Log warning, reduce motion speed")
    critical_temp: float = Field(default=80.0, description="Stop all motion, alert")

    # Auto-reduce LLM usage if too hot
    llm_throttle_temp: float = Field(default=70.0, description="Skip non-essential LLM calls above this")


class PhraseCacheConfig(BaseModel):
    """Local phrase cache for instant robot responses.

    LEARNING NOTE: Instead of calling the LLM for every response, we cache
    common phrases locally. This gives instant responses for frequent
    interactions (greetings, dance announcements, safety warnings).

    WHY: LLM calls take 1-5 seconds. For a dance robot that needs to
    respond in real-time to music and audience, that's too slow. The
    phrase cache provides sub-millisecond responses for known phrases.
    """
    enabled: bool = Field(default=True, description="Enable phrase caching")
    db_path: str = Field(default="dance_robot/data/phrases.db", description="SQLite cache path")

    # When True, learned phrases from LLM are saved to cache
    learn_new_phrases: bool = Field(default=True, description="Cache new LLM responses")

    # Minimum similarity for fuzzy matching (0.0-1.0)
    fuzzy_min_similarity: float = Field(default=0.4, description="Min similarity for fuzzy match")

    # How many recent phrases to exclude from selection (variety)
    variety_window: int = Field(default=20, description="Recent phrases to avoid repeating")


class KeepaliveConfig(BaseModel):
    """Keepalive pings for STT, TTS, and local LLM.

    LEARNING NOTE: Some services (especially local Ollama) unload models
    after a period of inactivity. Keepalive pings prevent this by sending
    periodic lightweight requests to keep the model loaded in RAM.

    WHY: Reloading a model takes 10-30 seconds on the Pi. If the robot
    is idle between dances and the model unloads, the next dance request
    would have a long delay. Keepalive prevents this.
    """
    enabled: bool = Field(default=True, description="Enable keepalive pings")

    # Ollama Local LLM keepalive
    ollama_local_interval: float = Field(default=120.0, description="Active mode ping interval (seconds)")
    ollama_local_idle_interval: float = Field(default=300.0, description="Idle mode ping interval (seconds)")

    # Whisper STT keepalive
    whisper_interval: float = Field(default=300.0, description="STT keepalive interval (seconds)")

    # Edge TTS keepalive
    edge_tts_interval: float = Field(default=600.0, description="TTS keepalive interval (seconds)")


class DanceConfig(BaseModel):
    """Dance module configuration.

    LEARNING NOTE: The dance module is the heart of the robot. It manages
    dance routines, beat synchronization, move execution, and the dance
    database. It coordinates between beat detection, kinematics, and the
    servo driver to produce fluid, musical movement.

    WHY: Dancing is the robot's primary purpose. Every other subsystem
    (sensors, safety, voice, web) exists to support the dance capability.
    """
    enabled: bool = Field(default=True, description="Enable dance module")

    # Default safety level for dancing
    dance_safety_level: str = Field(default="strict", description="Dance safety: strict/normal/performance/disabled")

    # Beat detector integration
    beat_detection_enabled: bool = Field(default=True, description="Enable beat-synchronized dancing")
    beat_sample_rate: int = Field(default=22050, description="Audio sample rate for beat detection")
    beat_fft_size: int = Field(default=1024, description="FFT window size")
    beat_hop_size: int = Field(default=512, description="FFT hop size (50% overlap)")
    beat_min_bpm: int = Field(default=60, description="Minimum detectable BPM")
    beat_max_bpm: int = Field(default=200, description="Maximum detectable BPM")
    beat_sensitivity: float = Field(default=1.5, description="Onset detection sensitivity")
    beat_mock_bpm: float = Field(default=120.0, description="Synthetic BPM for mock mode")

    # Auto-dance when beat detected for > 8 consecutive beats
    auto_dance: bool = Field(default=False, description="Auto-start dancing on beat detection")
    auto_dance_min_confidence: float = Field(default=0.6, description="Min confidence for auto-dance")

    # Dance database
    dance_db_path: str = Field(default="dance_robot/data/dances.db", description="Dance database path")

    # Dance learning
    max_dance_duration_seconds: float = Field(default=300.0, description="Max dance routine duration")
    min_dance_duration_seconds: float = Field(default=10.0, description="Min dance routine duration")


class BeatDetectorConfig(BaseModel):
    """Beat detection & BPM estimation for dance mode.

    LEARNING NOTE: Beat detection analyses audio in the frequency domain
    to find rhythmic pulses (drum kicks, bass notes). The detector computes
    spectral flux (how fast the spectrum changes), finds onsets (sudden
    energy increases), and estimates BPM via autocorrelation of the onset
    envelope.

    Sample rate is 22050 Hz — lower than CD quality but enough for rhythm.
    Why? Beat detection needs frequency resolution to separate bass from
    treble. 22050 Hz gives 11 kHz bandwidth, enough for music. We could
    go higher (44100 = CD quality) but 22050 halves the CPU load while
    still capturing the rhythmic spectrum (bass and mid frequencies where
    beats live).
    """
    enabled: bool = Field(default=True, description="Enable beat detection")

    # Audio capture
    sample_rate: int = Field(default=22050, description="Hz — lower than CD but enough for rhythm")
    fft_size: int = Field(default=1024, description="FFT window size (power of 2 for efficiency)")
    hop_size: int = Field(default=512, description="How far we advance between FFTs (50% overlap)")
    input_device_index: int = Field(default=-1, description="-1 = system default microphone")

    # BPM search range
    min_bpm: int = Field(default=60, description="Slowest beat we'll detect (ballad)")
    max_bpm: int = Field(default=200, description="Fastest beat we'll detect (drum & bass)")

    # Onset detection
    sensitivity: float = Field(default=1.5, description="Onset threshold multiplier (higher = fewer false beats)")

    # Analysis cadence
    analysis_interval_frames: int = Field(default=43, description="Re-estimate BPM every ~1 second of audio")

    # History
    history_size: int = Field(default=200, description="How many recent beats to keep for visualization")

    # Mock mode
    mock_bpm: float = Field(default=120.0, description="Synthetic BPM for mock mode (no hardware)")


class TelemetryConfig(BaseModel):
    """Wi-Fi telemetry and remote logging configuration.

    LEARNING NOTE: Telemetry logs all sensor readings, dance events, and
    system status to a SQLite database. This data is invaluable for
    debugging, performance analysis, and dance quality improvement.

    WHY: When the robot does something unexpected during a dance, you need
    to know what all 18 servos, the IMU, and the beat detector were doing
    at that exact moment. Telemetry gives you that replay capability.
    """
    enabled: bool = Field(default=True, description="Enable telemetry logging")
    db_path: str = Field(default="dance_robot/data/telemetry.db", description="SQLite database path")
    persist_interval_seconds: float = Field(default=5.0, description="How often to persist readings")
    max_records: int = Field(default=100_000, description="Max records (auto-prune old data)")


class SenseHATConfig(BaseModel):
    """Sense HAT (B) configuration — ICM20948 IMU + environmental sensors + LED matrix.

    LEARNING NOTE: The Sense HAT (B) is an all-in-one sensor board for the
    Raspberry Pi. It includes:
    - ICM20948: 9-DOF IMU (accel/gyro/mag)
    - LPS25HB: Pressure and temperature sensor
    - HTS221: Humidity and temperature sensor
    - 8×8 RGB LED matrix
    - 5-button joystick

    WHY: The Sense HAT gives us orientation, environmental data, a display,
    and user input in a single HAT. Perfect for a dance robot that needs
    to know its orientation, show status, and accept simple commands.
    """
    enabled: bool = Field(default=True, description="Enable Sense HAT")

    # IMU (ICM20948)
    imu_enabled: bool = Field(default=True, description="Enable IMU readings")
    imu_sample_rate_hz: float = Field(default=50.0, description="IMU sample rate")

    # Environmental sensors
    environmental_enabled: bool = Field(default=True, description="Enable temp/humidity/pressure")
    environmental_sample_rate_hz: float = Field(default=1.0, description="Environmental sample rate")

    # LED matrix
    led_matrix_enabled: bool = Field(default=True, description="Enable 8×8 LED matrix")
    led_brightness: float = Field(default=0.5, description="LED brightness (0.0-1.0)")
    led_rotation: int = Field(default=0, description="LED matrix rotation (0/90/180/270)")

    # Joystick
    joystick_enabled: bool = Field(default=True, description="Enable 5-button joystick")
    joystick_poll_rate_hz: float = Field(default=10.0, description="Joystick poll rate")

    # Gesture detection
    gesture_detection_enabled: bool = Field(default=True, description="Detect shake/double-tap gestures")


class DanceLearnerConfig(BaseModel):
    """Dance learning from YouTube configuration.

    LEARNING NOTE: The robot learns dances by watching YouTube videos.
    It uses pose estimation (MediaPipe/OpenPose) to extract human joint
    positions, then maps them to hexapod kinematics. The learning is
    iterative — it watches, tries, evaluates, and refines.

    WHY: Hardcoding dance moves is limiting. Learning from video lets the
    robot absorb any dance style — African traditional, hip-hop, ballet —
    by watching and imitating, just like a human dancer.
    """
    enabled: bool = Field(default=True, description="Enable dance learning")

    # Video source
    youtube_dl_path: str = Field(default="yt-dlp", description="Path to yt-dlp binary")
    video_cache_dir: str = Field(default="dance_robot/data/videos", description="Downloaded video cache")

    # Pose estimation
    pose_model: str = Field(default="mediapipe", description="Pose estimation model")
    pose_confidence_threshold: float = Field(default=0.5, description="Min pose detection confidence")
    keypoint_smoothing_window: int = Field(default=5, description="Frames to smooth keypoints over")

    # Mapping human poses to hexapod
    # WHY: Humans have 2 legs, hexapods have 6. We need to map human dance
    # moves to hexapod movements creatively. The LLM helps with this mapping.
    use_llm_for_mapping: bool = Field(default=True, description="Use LLM to map human→hexapod poses")
    mapping_model: str = Field(default="llama3.2:3b", description="Model for pose mapping")


class IterationConfig(BaseModel):
    """Iterative dance refinement configuration.

    LEARNING NOTE: The robot doesn't just learn a dance once. It iteratively
    refines: watch → try → evaluate (via camera/IMU) → adjust → try again.
    Each iteration improves timing, smoothness, and style accuracy.

    WHY: First attempts at a new dance are usually rough. Iterative refinement
    is how the robot "practices" — just like a human dancer rehearsing.
    """
    enabled: bool = Field(default=True, description="Enable iterative refinement")
    max_iterations: int = Field(default=10, description="Max refinement iterations per dance")
    min_improvement_threshold: float = Field(default=0.05, description="Min score improvement to continue")
    evaluation_metrics: list[str] = Field(
        default=["timing_accuracy", "smoothness", "pose_similarity", "beat_sync"],
        description="Metrics used for dance evaluation"
    )


class DanceDBConfig(BaseModel):
    """Dance database curation configuration.

    LEARNING NOTE: The dance database stores learned dances with metadata:
    name, style, BPM range, difficulty, move sequence, and quality score.
    Dances can be tagged, searched, and combined into medleys.

    WHY: A curated dance database lets the robot build a repertoire. It can
    mix and match moves from different dances, create medleys, and adapt
    to different music styles on the fly.
    """
    db_path: str = Field(default="dance_robot/data/dances.db", description="Dance database path")
    auto_curate: bool = Field(default=True, description="Auto-curate new dances into database")
    min_quality_score: float = Field(default=0.6, description="Min score to add to database")
    max_dances: int = Field(default=1000, description="Max dances in database")


class AlwaysOnBeatConfig(BaseModel):
    """Always-on beat detection for spontaneous dancing.

    LEARNING NOTE: When enabled, the robot continuously listens for music
    and can spontaneously start dancing when it detects a strong beat.
    This makes the robot feel alive and responsive to its environment.

    WHY: A robot that only dances on command feels like a tool. A robot
    that spontaneously dances to music feels like a creature with its
    own personality.
    """
    enabled: bool = Field(default=False, description="Enable always-on beat listening")
    min_beat_streak: int = Field(default=8, description="Consecutive beats to trigger dancing")
    cooldown_seconds: float = Field(default=30.0, description="Min time between spontaneous dances")
    max_spontaneous_duration: float = Field(default=60.0, description="Max spontaneous dance duration")


class VoiceLearnerConfig(BaseModel):
    """Voice command learning configuration.

    LEARNING NOTE: The robot can learn new voice commands through natural
    conversation. When the LLM encounters a new command pattern, it can
    save it to the phrase cache for future instant recognition.

    WHY: Pre-programming every possible voice command is impossible. Letting
    the robot learn new commands through interaction makes it adaptable.
    """
    enabled: bool = Field(default=True, description="Enable voice command learning")
    min_confidence: float = Field(default=0.7, description="Min confidence to learn new command")
    max_learned_commands: int = Field(default=500, description="Max learned commands")


# ─── Main Config ─────────────────────────────────────────────────────────


class MainConfig(BaseSettings):
    """Top-level Dance Robot configuration.

    Environment variables override these defaults.
    Prefix: DANCE_ROBOT_ (e.g., DANCE_ROBOT_HARDWARE_MODE=real)

    LEARNING NOTE: The env_nested_delimiter="__" means nested configs can
    be set via environment variables like:
        DANCE_ROBOT_SAFETY__LEVEL=adult
        DANCE_ROBOT_SERVO__I2C_ADDRESS=0x41

    WHY: This is the standard pydantic-settings pattern. It lets us
    configure every aspect of the robot from environment variables,
    Docker compose files, or systemd service files without touching code.
    """
    model_config = SettingsConfigDict(
        env_prefix="DANCE_ROBOT_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Core
    hardware_mode: HardwareMode = Field(default=HardwareMode.MOCK, description="REAL or MOCK")
    robot_name: str = Field(default="Dance Robot", description="Robot's name")
    log_level: str = Field(default="INFO", description="Log level: DEBUG/INFO/WARNING/ERROR")

    # Subsystems
    servo: ServoConfig = Field(default_factory=ServoConfig, description="Servo driver config")
    gait: GaitConfig = Field(default_factory=GaitConfig, description="Gait parameters")
    safety: SafetyConfig = Field(default_factory=SafetyConfig, description="Safety governor config")
    camera: CameraConfig = Field(default_factory=CameraConfig, description="Camera config")
    imu: IMUConfig = Field(default_factory=IMUConfig, description="IMU sensor config")
    ultrasonic: UltrasonicConfig = Field(default_factory=UltrasonicConfig, description="Ultrasonic sensor config")
    battery: BatteryConfig = Field(default_factory=BatteryConfig, description="Battery monitor config")
    oled: OLEDConfig = Field(default_factory=OLEDConfig, description="OLED display config")
    led: LEDConfig = Field(default_factory=LEDConfig, description="LED controller config")
    voice: VoiceConfig = Field(default_factory=VoiceConfig, description="Voice pipeline config")
    cortex: CortexConfig = Field(default_factory=CortexConfig, description="LLM cortex config")
    web: WebConfig = Field(default_factory=WebConfig, description="Web dashboard config")
    thermal: ThermalConfig = Field(default_factory=ThermalConfig, description="Thermal monitor config")
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig, description="Telemetry config")
    phrase_cache: PhraseCacheConfig = Field(default_factory=PhraseCacheConfig, description="Phrase cache config")
    keepalive: KeepaliveConfig = Field(default_factory=KeepaliveConfig, description="Keepalive config")
    dance: DanceConfig = Field(default_factory=DanceConfig, description="Dance module config")
    beat_detector: BeatDetectorConfig = Field(default_factory=BeatDetectorConfig, description="Beat detector config")
    sense_hat: SenseHATConfig = Field(default_factory=SenseHATConfig, description="Sense HAT config")
    dance_learner: DanceLearnerConfig = Field(default_factory=DanceLearnerConfig, description="Dance learner config")
    iteration: IterationConfig = Field(default_factory=IterationConfig, description="Iteration config")
    dance_db: DanceDBConfig = Field(default_factory=DanceDBConfig, description="Dance database config")
    always_on_beat: AlwaysOnBeatConfig = Field(default_factory=AlwaysOnBeatConfig, description="Always-on beat config")
    voice_learner: VoiceLearnerConfig = Field(default_factory=VoiceLearnerConfig, description="Voice learner config")

    # Enabled subsystems
    enabled_modules: list[str] = Field(default=[
        "servo", "gait", "safety", "camera", "imu", "ultrasonic",
        "battery", "oled", "led", "voice", "cortex", "web", "thermal",
        "telemetry", "phrase_cache", "keepalive", "dance", "beat_detector",
        "sense_hat", "dance_learner", "iteration", "dance_db",
        "always_on_beat", "voice_learner",
    ], description="List of enabled subsystem modules")


# Singleton accessor
_config: MainConfig | None = None


def get_config() -> MainConfig:
    """Get the global config singleton (lazy-initialized).

    LEARNING NOTE: Singleton pattern ensures all modules share the same
    config instance. Changes to the config (e.g., via CLI overrides) are
    immediately visible to all modules.

    WHY: Without a singleton, each module might create its own config
    with different values, leading to inconsistent behavior.
    """
    global _config
    if _config is None:
        _config = MainConfig()
    return _config


def reload_config() -> MainConfig:
    """Force reload config from environment.

    LEARNING NOTE: This is called after CLI argument parsing to apply
    command-line overrides. It creates a fresh MainConfig that picks up
    any environment variable changes.

    WHY: CLI args like --mode real need to override the default config.
    reload_config() ensures the new values take effect.
    """
    global _config
    _config = MainConfig()
    return _config
