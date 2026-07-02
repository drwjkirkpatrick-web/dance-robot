#!/usr/bin/env python3
# main.py — Dance Robot main entry point
#
# This is the top-level orchestrator. It:
# 1. Loads configuration
# 2. Initializes all subsystems (sensors, brain, motion, peripherals, web)
# 3. Manages startup/shutdown order
# 4. Runs the main asyncio event loop
#
# Startup order (dependencies flow downward):
#   Config → EventBus → Safety → ServoDriver → SenseHAT → BeatDetector →
#   DanceEngine → PhraseCache → Cortex → Voice(STT/TTS) → Web → Keepalive
#
# Shutdown order (reverse):
#   Keepalive → Web → Voice → Cortex → PhraseCache → DanceEngine →
#   BeatDetector → SenseHAT → ServoDriver → Safety → EventBus
#
# LEARNING NOTE: Startup order matters. Each module may depend on modules
# started before it. For example, the DanceEngine needs the ServoDriver
# and BeatDetector to be running before it can execute dance moves.
#
# WHY: Ordered startup prevents race conditions and ensures dependencies
# are available when needed. Reverse-order shutdown ensures resources
# are released in the correct sequence.
#
# Usage:
#   python -m dance_robot.main                    # Run with mock hardware
#   DANCE_ROBOT_HARDWARE_MODE=real python -m dance_robot.main  # Run on Pi
#   python -m dance_robot.main --safety child     # Override safety level
#   python -m dance_robot.main --log-level DEBUG # Verbose logging
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import asyncio
import signal
import sys
import time
from typing import Any

from loguru import logger

from dance_robot import __version__
from dance_robot.config import (
    HardwareMode,
    LLMMode,
    SafetyLevel,
    get_config,
    reload_config,
)
from dance_robot.event_bus import Event, EventBus, EventType, get_event_bus


# ─── Logger Setup ───────────────────────────────────────────────────────


def setup_logging(level: str = "INFO") -> None:
    """Configure loguru logging.

    LEARNING NOTE: Loguru is a modern logging library that's simpler than
    the standard logging module. It supports colored output, structured
    logging, and automatic rotation.

    WHY: Good logging is essential for debugging a complex robot system.
    Loguru gives us rich, readable logs with minimal configuration.
    """
    logger.remove()  # Remove default handler
    logger.add(
        sys.stderr,
        level=level,
        format=(
            "<green>{time:HH:mm:ss.SSS}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
            "<level>{message}</level>"
        ),
    )
    # Also log to file for persistent records
    logger.add(
        "dance_robot/data/dance_robot.log",
        level="DEBUG",
        rotation="10 MB",
        retention="7 days",
        compression="gz",
    )


# ─── Dance Robot Orchestrator ───────────────────────────────────────────


class MainOrchestrator:
    """Top-level robot orchestrator.

    Manages the lifecycle of all subsystems:
    - Safety Governor (always first to start, last to stop)
    - Hardware modules (servo driver, Sense HAT, kinematics)
    - Sensor modules (camera, IMU, ultrasonic, battery, thermal)
    - Dance system (beat detector, dance engine, dance learner)
    - Brain (LLM cortex, phrase cache)
    - Voice pipeline (STT, TTS, voice learner)
    - Peripherals (OLED, LEDs, telemetry)
    - Web dashboard (FastAPI + WebSocket)
    - Keepalive (keeps services warm)

    LEARNING NOTE: The orchestrator uses graceful degradation. If a module
    fails to start, it logs a warning and continues. The robot can operate
    with partial functionality rather than failing completely.

    WHY: In a complex system with many hardware dependencies, it's better
    to run with reduced capabilities than to crash entirely. A robot that
    can still dance (even without the camera) is better than one that
    won't start at all.
    """

    def __init__(self):
        """Initialize the orchestrator."""
        self.config = get_config()
        self.bus = get_event_bus()
        self.modules: dict[str, Any] = {}
        self._running = False
        self._start_time = time.time()

    async def start(self) -> None:
        """Start all subsystems in dependency order.

        LEARNING NOTE: Each module is started in a try/except block.
        If a module fails, we log the error and continue. This is
        graceful degradation — the robot works with what it has.

        WHY: Hardware failures are common in robotics. A loose I2C
        connection shouldn't prevent the entire robot from operating.
        """
        mode = self.config.hardware_mode
        logger.info(
            "🕷️  Dance Robot v{} starting up (mode: {}, safety: {})",
            __version__, mode.value, self.config.safety.level.value,
        )

        # Publish startup event
        await self.bus.publish(Event(
            type=EventType.SYSTEM_STARTUP,
            data={"version": __version__, "mode": mode.value},
            source="main",
        ))

        if mode == HardwareMode.MOCK:
            logger.info("🧪 Running in MOCK mode — all hardware simulated")
        else:
            logger.info("🔧 Running in REAL hardware mode on Raspberry Pi 5")

        # ── Phase 1: Safety Governor (CRITICAL — must be first) ──
        # WHY: Safety must be active before any hardware is initialized.
        # If a servo starts moving during init, safety catches it.
        await self._start_module(
            "safety",
            lambda: self._import_and_create("dance_robot.safety", "SafetyGovernor", self.config.safety),
        )

        # ── Phase 2: Hardware modules ──
        await self._start_hardware()

        # ── Phase 3: Sensor modules ──
        await self._start_sensors()

        # ── Phase 4: Dance system ──
        await self._start_dance()

        # ── Phase 5: Brain (cortex + phrase cache) ──
        await self._start_brain()

        # ── Phase 6: Voice pipeline ──
        await self._start_voice()

        # ── Phase 7: Peripherals ──
        await self._start_peripherals()

        # ── Phase 8: Keepalive ──
        await self._start_keepalive()

        # ── Phase 9: Web dashboard (last — depends on all above) ──
        await self._start_web()

        self._running = True
        await self.bus.publish(Event(
            type=EventType.SYSTEM_READY,
            data={"uptime": time.time() - self._start_time},
            source="main",
        ))

        elapsed = time.time() - self._start_time
        logger.info("✅ Dance Robot is ready! (startup took {:.1f}s)", elapsed)
        logger.info(
            "🌐 Dashboard: http://{}:{}/",
            self._get_ip(),
            self.config.web.port,
        )

    async def stop(self) -> None:
        """Stop all subsystems in reverse order.

        LEARNING NOTE: Shutdown order is the reverse of startup order.
        This ensures that dependent modules are stopped before their
        dependencies. For example, the web dashboard is stopped before
        the event bus, so no new events are published during shutdown.

        WHY: Reverse-order shutdown prevents "use after free" errors
        where a module tries to use a resource that's already been
        released.
        """
        logger.info("🕷️  Dance Robot shutting down...")
        self._running = False

        await self.bus.publish(Event(
            type=EventType.SYSTEM_SHUTDOWN,
            data={},
            source="main",
        ))

        # Stop in reverse order
        for name in reversed(list(self.modules.keys())):
            module = self.modules[name]
            try:
                if hasattr(module, "stop"):
                    await module.stop()
                logger.debug(f"Stopped {name}")
            except Exception as e:
                logger.error(f"Error stopping {name}: {e}")

        self.modules.clear()
        logger.info("👋 Dance Robot stopped. Goodbye!")

    # ─── Module Starters ──────────────────────────────────────────────

    async def _start_module(self, name: str, factory: callable) -> None:
        """Start a single module with error handling.

        LEARNING NOTE: This is the graceful degradation pattern. If a
        module fails to start, we log the error and continue. The robot
        operates with reduced functionality.

        WHY: A single failed module shouldn't crash the entire robot.
        The show must go on — even if the camera is down, the robot
        can still dance to pre-loaded routines.

        Args:
            name: Module name (for logging and tracking).
            factory: Callable that creates the module instance.
        """
        try:
            module = factory()
            if hasattr(module, "start"):
                await module.start()
            self.modules[name] = module
            logger.info(f"✅ Module started: {name}")
        except Exception as e:
            logger.warning(f"⚠️  Module {name} failed to start: {e} — continuing without it")

    async def _start_hardware(self) -> None:
        """Initialize hardware modules.

        LEARNING NOTE: Hardware modules are started in order of dependency.
        ServoDriver first (other modules may need to move servos), then
        SenseHAT (provides IMU data), then Kinematics (needs servo config).

        WHY: The servo driver must be ready before any module tries to
        move the robot. Sense HAT provides orientation data that the
        kinematics module uses for body pose calculations.
        """
        enabled = self.config.enabled_modules

        if "servo" in enabled:
            await self._start_module(
                "servo",
                lambda: self._import_and_create(
                    "dance_robot.hardware.servo_driver", "ServoDriver", self.config.servo
                ),
            )

        if "sense_hat" in enabled:
            await self._start_module(
                "sense_hat",
                lambda: self._import_and_create(
                    "dance_robot.hardware.sense_hat", "SenseHAT", self.config.sense_hat
                ),
            )

        # Kinematics is always started (pure math, no hardware dependency)
        await self._start_module(
            "kinematics",
            lambda: self._import_and_create(
                "dance_robot.hardware.kinematics", "Kinematics"
            ),
        )

    async def _start_sensors(self) -> None:
        """Initialize sensor modules.

        LEARNING NOTE: Sensors are started after hardware because they
        may need I2C bus access that was initialized by hardware modules.

        WHY: The I2C bus is shared. We initialize it once in the hardware
        layer and sensors use the already-configured bus.
        """
        enabled = self.config.enabled_modules

        if "camera" in enabled:
            await self._start_module(
                "camera",
                lambda: self._create_placeholder("CameraModule"),
            )

        if "imu" in enabled:
            await self._start_module(
                "imu",
                lambda: self._create_placeholder("IMUModule"),
            )

        if "ultrasonic" in enabled:
            await self._start_module(
                "ultrasonic",
                lambda: self._create_placeholder("UltrasonicModule"),
            )

        if "battery" in enabled:
            await self._start_module(
                "battery",
                lambda: self._create_placeholder("BatteryMonitor"),
            )

        if "thermal" in enabled:
            await self._start_module(
                "thermal",
                lambda: self._create_placeholder("ThermalMonitor"),
            )

    async def _start_dance(self) -> None:
        """Initialize the dance system.

        LEARNING NOTE: The dance system has three components:
        1. BeatDetector — listens for musical beats
        2. DanceEngine — executes dance routines
        3. DanceLearner — learns new dances from video

        They're started in dependency order: beat detection must be
        running before the dance engine can sync moves to music.

        WHY: Beat-synchronized dancing is the robot's killer feature.
        The beat detector provides the tempo, the dance engine maps
        moves to beats, and the learner expands the repertoire.
        """
        enabled = self.config.enabled_modules

        if "beat_detector" in enabled:
            await self._start_module(
                "beat_detector",
                lambda: self._create_placeholder("BeatDetector"),
            )

        if "dance" in enabled:
            await self._start_module(
                "dance_engine",
                lambda: self._create_placeholder("DanceEngine"),
            )

        if "dance_learner" in enabled:
            await self._start_module(
                "dance_learner",
                lambda: self._create_placeholder("DanceLearner"),
            )

    async def _start_brain(self) -> None:
        """Initialize the LLM brain.

        LEARNING NOTE: The brain has two components:
        1. Cortex — LLM-based decision making
        2. PhraseCache — local cache for instant responses

        The phrase cache is started before the cortex because the cortex
        may use cached responses to avoid unnecessary LLM calls.

        WHY: LLM calls are expensive (time and compute). The phrase cache
        provides instant responses for common interactions, reducing LLM
        load and improving responsiveness.
        """
        enabled = self.config.enabled_modules

        if "phrase_cache" in enabled:
            await self._start_module(
                "phrase_cache",
                lambda: self._create_placeholder("PhraseCache"),
            )

        if "cortex" in enabled:
            await self._start_module(
                "cortex",
                lambda: self._create_placeholder("Cortex"),
            )

    async def _start_voice(self) -> None:
        """Initialize voice pipeline.

        LEARNING NOTE: The voice pipeline has three components:
        1. STT (Speech-to-Text) — converts spoken words to text
        2. TTS (Text-to-Speech) — converts text to spoken words
        3. VoiceLearner — learns new voice commands

        WHY: Voice interaction makes the robot feel alive. The audience
        can request dances, ask questions, and receive verbal responses.
        """
        enabled = self.config.enabled_modules

        if "voice" in enabled:
            await self._start_module(
                "stt",
                lambda: self._create_placeholder("STTModule"),
            )
            await self._start_module(
                "tts",
                lambda: self._create_placeholder("TTSModule"),
            )

        if "voice_learner" in enabled:
            await self._start_module(
                "voice_learner",
                lambda: self._create_placeholder("VoiceLearner"),
            )

    async def _start_peripherals(self) -> None:
        """Initialize peripheral devices.

        LEARNING NOTE: Peripherals provide visual feedback and data logging:
        - OLED: Shows robot status on a small screen
        - LEDs: Color-coded status indicators
        - Telemetry: Logs all sensor data for later analysis

        WHY: Peripherals make the robot's state visible without needing
        the web dashboard. The OLED shows battery, dance, and safety
        status at a glance.
        """
        enabled = self.config.enabled_modules

        if "oled" in enabled:
            await self._start_module(
                "oled",
                lambda: self._create_placeholder("OLEDDisplay"),
            )

        if "led" in enabled:
            await self._start_module(
                "led",
                lambda: self._create_placeholder("LEDController"),
            )

        if "telemetry" in enabled:
            await self._start_module(
                "telemetry",
                lambda: self._create_placeholder("TelemetryLogger"),
            )

    async def _start_keepalive(self) -> None:
        """Initialize the keepalive manager.

        LEARNING NOTE: Keepalive prevents services (Ollama, Whisper, TTS)
        from unloading due to inactivity. It sends periodic lightweight
        pings to keep models loaded in RAM.

        WHY: Reloading a model takes 10-30 seconds on the Pi. If the robot
        is idle between dances and the model unloads, the next interaction
        would have a long delay. Keepalive prevents this.
        """
        if "keepalive" not in self.config.enabled_modules:
            return
        if not self.config.keepalive.enabled:
            return

        await self._start_module(
            "keepalive",
            lambda: self._create_placeholder("KeepaliveManager"),
        )

    async def _start_web(self) -> None:
        """Start the web dashboard.

        LEARNING NOTE: The web dashboard runs as a background thread
        (uvicorn) so it doesn't block the asyncio event loop. This
        allows the robot to serve the dashboard while simultaneously
        processing sensor data and executing dance moves.

        WHY: The web server must not block the real-time control loop.
        Running it in a separate thread ensures dashboard requests don't
        delay servo updates or sensor polling.
        """
        if "web" not in self.config.enabled_modules:
            return

        try:
            import threading
            import uvicorn

            config = uvicorn.Config(
                "dance_robot.web.server:app",
                host=self.config.web.host,
                port=self.config.web.port,
                log_level="warning",
                access_log=False,
            )
            server = uvicorn.Server(config)

            # Run uvicorn in a thread so it doesn't block the asyncio loop
            def run_uvicorn():
                asyncio.set_event_loop(asyncio.new_event_loop())
                server.run()

            thread = threading.Thread(target=run_uvicorn, daemon=True)
            thread.start()
            self.modules["web"] = thread
            logger.info(f"🌐 Web dashboard on port {self.config.web.port}")
        except ImportError:
            logger.warning("⚠️  uvicorn not installed — web dashboard unavailable")
        except Exception as e:
            logger.warning(f"⚠️  Web dashboard failed to start: {e}")

    # ─── Helpers ──────────────────────────────────────────────────────

    def _import_and_create(self, module_path: str, class_name: str, *args, **kwargs) -> Any:
        """Dynamically import a module and create an instance.

        LEARNING NOTE: Dynamic imports allow the orchestrator to start
        modules without hard dependencies. If a module's file is missing
        or has import errors, the orchestrator catches the error and
        continues.

        WHY: This is the graceful degradation pattern at the import level.
        A missing dependency (e.g., numpy not installed) shouldn't prevent
        the entire robot from starting.

        Args:
            module_path: Dotted module path (e.g., 'dance_robot.hardware.servo_driver').
            class_name: Class name to instantiate.
            *args, **kwargs: Passed to the class constructor.

        Returns:
            An instance of the specified class.
        """
        import importlib
        module = importlib.import_module(module_path)
        cls = getattr(module, class_name)
        return cls(*args, **kwargs)

    def _create_placeholder(self, name: str) -> Any:
        """Create a placeholder module for not-yet-implemented subsystems.

        LEARNING NOTE: Placeholders allow the orchestrator to start modules
        that haven't been fully implemented yet. They log a warning and
        provide no-op start()/stop() methods.

        WHY: This enables incremental development. We can build and test
        the orchestrator before all subsystems are complete. Placeholders
        are replaced with real implementations as they're built.
        """

        class PlaceholderModule:
            def __init__(self, module_name: str):
                self.name = module_name
                logger.info(f"📦 {module_name}: placeholder module (not yet implemented)")

            async def start(self) -> None:
                logger.debug(f"📦 {self.name}: placeholder start")

            async def stop(self) -> None:
                logger.debug(f"📦 {self.name}: placeholder stop")

        return PlaceholderModule(name)

    def _get_ip(self) -> str:
        """Get the Pi's local IP address.

        LEARNING NOTE: This uses a UDP socket trick — we don't actually
        send data, we just connect to a public IP to determine which
        local interface would be used.

        WHY: The robot needs to tell the user which IP to connect to
        for the web dashboard. This is more reliable than parsing
        ifconfig output.
        """
        import socket
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except Exception:
            return "localhost"

    async def run_forever(self) -> None:
        """Run the robot until interrupted.

        LEARNING NOTE: This is the main event loop. After starting all
        modules, it sleeps in 1-second intervals until interrupted.
        The actual work happens in background tasks (sensor polling,
        event handlers, etc.).

        WHY: The orchestrator's job is to manage lifecycle, not to do
        the actual work. Once modules are started, they run independently
        via the event bus and background tasks.
        """
        await self.start()

        # Keep running until interrupted
        try:
            while self._running:
                await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            pass
        finally:
            await self.stop()


# ─── CLI Entry Point ─────────────────────────────────────────────────────


def main():
    """CLI entry point for Dance Robot.

    LEARNING NOTE: The CLI supports overriding config values via command-line
    arguments. This is useful for testing different configurations without
    editing files or setting environment variables.

    WHY: During development, you often need to switch between mock and real
    mode, or test different safety levels. CLI args make this quick and easy.

    Usage:
        python -m dance_robot.main
        python -m dance_robot.main --mode real
        python -m dance_robot.main --safety adult --log-level DEBUG
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Dance Robot — AI-powered hexapod dance robot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m dance_robot.main                     # Mock mode, child safety
  python -m dance_robot.main --mode real          # Real hardware
  python -m dance_robot.main --safety adult       # Adult safety level
  python -m dance_robot.main --llm local           # Use local Ollama
  python -m dance_robot.main --log-level DEBUG    # Verbose logging
        """,
    )
    parser.add_argument(
        "--mode", choices=["real", "mock"], default=None,
        help="Hardware mode (default: from config/env)",
    )
    parser.add_argument(
        "--safety", choices=["child", "adult", "expert", "disabled"],
        default=None, help="Safety level override",
    )
    parser.add_argument(
        "--llm", choices=["cloud", "local"], default=None,
        help="LLM mode override",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Log level (default: INFO)",
    )
    args = parser.parse_args()

    # Setup logging
    setup_logging(args.log_level)

    # Apply CLI overrides to config
    config = reload_config()
    if args.mode:
        config.hardware_mode = HardwareMode(args.mode)
        logger.info(f"Hardware mode override: {args.mode}")
    if args.safety:
        config.safety.level = SafetyLevel(args.safety)
        logger.info(f"Safety level override: {args.safety}")
    if args.llm:
        if args.llm == "cloud":
            config.cortex.mode = LLMMode.OLLAMA_CLOUD
        else:
            config.cortex.mode = LLMMode.OLLAMA_LOCAL
        logger.info(f"LLM mode override: {args.llm}")

    # Create and run the orchestrator
    orchestrator = MainOrchestrator()

    # Set up signal handling for graceful shutdown
    # WHY: SIGINT (Ctrl+C) and SIGTERM (systemd stop) should trigger
    # a clean shutdown, not an abrupt termination.
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    def _signal_handler():
        """Handle shutdown signals by scheduling a stop."""
        logger.info("Received shutdown signal — stopping...")
        asyncio.create_task(orchestrator.stop())

    for sig in [signal.SIGINT, signal.SIGTERM]:
        try:
            loop.add_signal_handler(sig, _signal_handler)
        except NotImplementedError:
            # Windows doesn't support add_signal_handler
            pass

    try:
        loop.run_until_complete(orchestrator.run_forever())
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received")
    finally:
        # Clean up pending tasks
        try:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        except Exception:
            pass
        loop.close()

    logger.info("Dance Robot exited")


if __name__ == "__main__":
    main()
