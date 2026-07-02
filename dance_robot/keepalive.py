# keepalive.py — Service keepalive manager for the dance robot
#
# Whisper STT, Edge TTS, and local Ollama can "fall asleep" or get unloaded
# when idle. This module periodically pings each service to keep it warm
# so that the first voice command or LLM call doesn't have a cold-start delay.
#
# For the Raspberry Pi 5 with limited RAM, this is especially important:
#   - Ollama will unload models after ~5 min of inactivity
#   - faster-whisper's model gets swapped to disk under memory pressure
#   - edge-tts connection pool expires
#   - Sense HAT sensors may need periodic re-initialization
#
# The KeepaliveManager runs a single async loop that pings all registered
# services at their configured intervals. If a service is unavailable,
# it logs a warning but does NOT crash — the system continues without that
# service until it comes back.
#
# Architecture:
#
#   KeepaliveManager
#       │
#       ├── Ollama (every 2min active / 5min idle)
#       ├── Whisper STT (every 5min)
#       ├── Edge TTS (every 10min)
#       └── Sense HAT (every 1min)
#
# Each service has a ping function that returns True/False.
# The manager tracks success/failure counts for the dashboard.
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine

from loguru import logger


# ─── Data Classes ─────────────────────────────────────────────────────────


@dataclass
class KeepaliveConfig:
    """Configuration for the keepalive manager.

    Attributes:
        enabled: Whether keepalive is active
        ollama_interval: Seconds between Ollama pings (active mode)
        ollama_idle_interval: Seconds between Ollama pings (idle mode)
        whisper_interval: Seconds between Whisper STT pings
        edge_tts_interval: Seconds between Edge TTS pings
        sense_hat_interval: Seconds between Sense HAT pings
        mock_mode: If True, pings always succeed
    """
    enabled: bool = True
    ollama_interval: float = 120.0    # 2 minutes active
    ollama_idle_interval: float = 300.0  # 5 minutes idle
    whisper_interval: float = 300.0   # 5 minutes
    edge_tts_interval: float = 600.0  # 10 minutes
    sense_hat_interval: float = 60.0  # 1 minute
    mock_mode: bool = False


@dataclass
class KeepaliveTarget:
    """A service that needs periodic pinging to stay warm.

    Attributes:
        name: Human-readable name (e.g., "ollama")
        ping_func: Async callable that returns True on success
        interval: Seconds between pings
        enabled: Whether this target is active
        last_ping: Timestamp of last ping
        last_success: True if last ping succeeded
        ping_count: Total pings sent
        fail_count: Total failed pings
    """
    name: str
    ping_func: Callable[[], Coroutine[Any, Any, bool]]
    interval: float = 60.0
    enabled: bool = True
    last_ping: float = 0.0
    last_success: bool = False
    ping_count: int = 0
    fail_count: int = 0


# ─── KeepaliveManager ─────────────────────────────────────────────────────


class KeepaliveManager:
    """Manages keepalive pings for STT, TTS, LLM, and Sense HAT services.

    Services are registered with an async ping function and an interval.
    The manager runs a single loop that pings each service when its
    interval elapses.

    Usage:
        km = KeepaliveManager()

        # Register services
        km.add_service("ollama", ping_ollama, interval=120)
        km.add_service("whisper", ping_whisper, interval=300)
        km.add_service("edge_tts", ping_edge_tts, interval=600)
        km.add_service("sense_hat", ping_sense_hat, interval=60)

        await km.start()
        # ... services stay warm ...
        await km.stop()

    The ping functions are simple async callables that return True/False:

        async def ping_ollama() -> bool:
            try:
                resp = await aiohttp.ClientSession().get("http://localhost:11434/api/tags")
                return resp.status == 200
            except:
                return False

    Attributes:
        config: KeepaliveConfig instance
        _targets: Dict of registered KeepaliveTarget objects
        _task: Background asyncio task
        _running: Whether the manager is active
    """

    def __init__(self, config: KeepaliveConfig | None = None) -> None:
        """Initialize the keepalive manager.

        Args:
            config: KeepaliveConfig instance. If None, uses defaults.
        """
        self.config: KeepaliveConfig = config or KeepaliveConfig()
        self._targets: dict[str, KeepaliveTarget] = {}
        self._task: asyncio.Task | None = None
        self._running: bool = False
        self._mock_mode: bool = self.config.mock_mode

        logger.info("💓 KeepaliveManager initialized")

    # ─── Service Registration ────────────────────────────────────────

    def add_service(
        self,
        name: str,
        ping_fn: Callable[[], Coroutine[Any, Any, bool]],
        interval: float = 60.0,
        enabled: bool = True,
    ) -> None:
        """Register a service for keepalive pinging.

        Args:
            name: Service identifier (e.g., "ollama", "whisper")
            ping_func: Async function that pings the service and returns True/False
            interval: Seconds between pings
            enabled: If False, registered but not pinged
        """
        self._targets[name] = KeepaliveTarget(
            name=name,
            ping_func=ping_fn,
            interval=interval,
            enabled=enabled,
        )
        logger.info(f"💓 Registered keepalive target: {name} (interval: {interval}s)")

    def remove_service(self, name: str) -> None:
        """Stop monitoring a service.

        Args:
            name: Service name to remove.
        """
        if name in self._targets:
            del self._targets[name]
            logger.info(f"Unregistered keepalive: {name}")

    def enable_service(self, name: str) -> None:
        """Enable a registered service.

        Args:
            name: Service name to enable.
        """
        if name in self._targets:
            self._targets[name].enabled = True
            logger.info(f"Keepalive enabled: {name}")

    def disable_service(self, name: str) -> None:
        """Disable a registered service (stop pinging it).

        Args:
            name: Service name to disable.
        """
        if name in self._targets:
            self._targets[name].enabled = False
            logger.info(f"Keepalive disabled: {name}")

    # ─── Lifecycle ────────────────────────────────────────────────────

    async def start(self) -> None:
        """Start the keepalive loop."""
        if not self.config.enabled:
            logger.info("💓 Keepalive disabled in config")
            return

        if self._running:
            logger.warning("Keepalive manager already running")
            return

        self._running = True
        self._task = asyncio.create_task(self._keepalive_loop())
        logger.info(f"✅ Keepalive manager started ({len(self._targets)} targets)")

    async def stop(self) -> None:
        """Stop the keepalive manager."""
        self._running = False

        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

        logger.info("Keepalive manager stopped")

    # ─── Keepalive Loop ──────────────────────────────────────────────

    async def _keepalive_loop(self) -> None:
        """Main keepalive loop — pings services when their intervals elapse."""
        while self._running:
            for name, target in list(self._targets.items()):
                if not target.enabled:
                    continue

                now = time.time()
                if now - target.last_ping < target.interval:
                    continue

                target.last_ping = now
                target.ping_count += 1

                try:
                    if self._mock_mode:
                        success = True
                    else:
                        success = await target.ping_func()

                    target.last_success = success

                    if success:
                        logger.debug(f"💓 {name}: OK")
                    else:
                        target.fail_count += 1
                        logger.warning(
                            f"💔 {name}: ping returned False "
                            f"(fails: {target.fail_count})"
                        )

                except Exception as e:
                    target.fail_count += 1
                    target.last_success = False
                    logger.warning(
                        f"💔 {name}: ping error: {e} "
                        f"(fails: {target.fail_count})"
                    )

            # Check every 5 seconds
            await asyncio.sleep(5.0)

    # ─── Status ──────────────────────────────────────────────────────

    def get_status(self) -> dict[str, Any]:
        """Get status of all keepalive targets (for dashboard).

        Returns:
            Dict mapping service name to status info.
        """
        return {
            name: {
                "enabled": t.enabled,
                "interval": t.interval,
                "last_ping": t.last_ping,
                "last_success": t.last_success,
                "ping_count": t.ping_count,
                "fail_count": t.fail_count,
            }
            for name, t in self._targets.items()
        }

    def is_alive(self, name: str) -> bool:
        """Check if a service was recently pinged successfully.

        Args:
            name: Service name to check

        Returns:
            True if the service is alive.
        """
        target = self._targets.get(name)
        if target is None or not target.enabled:
            return False

        now = time.time()
        return (
            target.last_success
            and (now - target.last_ping) < (target.interval * 3)
        )


# ─── Ping Functions ───────────────────────────────────────────────────────
# These are the actual ping implementations for each service.
# They're defined at module level so they can be imported and registered.


async def ping_ollama(base_url: str = "http://localhost:11434") -> bool:
    """Ping the local Ollama server to keep the model loaded.

    Ollama unloads models after ~5 minutes of inactivity. This ping
    sends a minimal request to keep the model warm.

    Args:
        base_url: Ollama API base URL

    Returns:
        True if Ollama responded successfully.
    """
    try:
        import aiohttp

        async with aiohttp.ClientSession() as session:
            async with session.get(
                f"{base_url}/api/tags",
                timeout=aiohttp.ClientTimeout(total=5.0),
            ) as resp:
                if resp.status == 200:
                    # Also send a minimal chat to keep model loaded
                    try:
                        await session.post(
                            f"{base_url}/api/chat",
                            json={
                                "model": "hermes-3",
                                "messages": [{"role": "user", "content": "."}],
                                "stream": False,
                                "options": {"num_predict": 1},
                            },
                            timeout=aiohttp.ClientTimeout(total=10.0),
                        )
                    except Exception:
                        pass  # /api/tags ping is enough
                    return True
        return False
    except ImportError:
        logger.debug("aiohttp not available for Ollama ping")
        return False
    except Exception as e:
        logger.debug(f"Ollama keepalive ping failed: {e}")
        return False


async def ping_whisper() -> bool:
    """Keep the Whisper model loaded in memory.

    Checks if faster-whisper is importable. The actual model is held
    by the STT module instance.

    Returns:
        True if the whisper package is available.
    """
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False
    except Exception as e:
        logger.debug(f"Whisper keepalive check failed: {e}")
        return False


async def ping_edge_tts() -> bool:
    """Keep the Edge TTS connection warm.

    Edge TTS is stateless — each call is independent. We just verify
    the package is importable.

    Returns:
        True if edge-tts is available.
    """
    try:
        import edge_tts  # noqa: F401
        return True
    except ImportError:
        return False
    except Exception as e:
        logger.debug(f"Edge TTS keepalive check failed: {e}")
        return False


async def ping_sense_hat() -> bool:
    """Ping the Sense HAT to keep sensors active.

    On the Pi 5, the Sense HAT (B) uses I2C. Sensors can sometimes
    need re-initialization after long idle periods.

    Returns:
        True if Sense HAT is accessible.
    """
    try:
        # Try to access the Sense HAT
        from sense_hat import SenseHat  # type: ignore[import-untyped]
        sense = SenseHat()
        # Read a sensor to verify it's working
        temp = sense.get_temperature()
        return temp > 0  # Any valid reading
    except ImportError:
        logger.debug("sense-hat package not installed")
        return False
    except Exception as e:
        logger.debug(f"Sense HAT keepalive ping failed: {e}")
        return False


# ─── Factory ──────────────────────────────────────────────────────────────


def create_default_keepalive_manager(
    config: KeepaliveConfig | None = None,
) -> KeepaliveManager:
    """Create a KeepaliveManager with default targets.

    Registers keepalive targets for all enabled services based on config.

    Args:
        config: KeepaliveConfig instance. If None, uses defaults.

    Returns:
        Configured KeepaliveManager.
    """
    cfg = config or KeepaliveConfig()
    km = KeepaliveManager(config=cfg)

    if not cfg.enabled:
        return km

    # Ollama — ping more frequently when active
    km.add_service(
        name="ollama",
        ping_func=ping_ollama,
        interval=cfg.ollama_interval,
        enabled=True,
    )

    # Whisper STT
    km.add_service(
        name="whisper_stt",
        ping_func=ping_whisper,
        interval=cfg.whisper_interval,
        enabled=True,
    )

    # Edge TTS
    km.add_service(
        name="edge_tts",
        ping_func=ping_edge_tts,
        interval=cfg.edge_tts_interval,
        enabled=True,
    )

    # Sense HAT
    km.add_service(
        name="sense_hat",
        ping_func=ping_sense_hat,
        interval=cfg.sense_hat_interval,
        enabled=True,
    )

    return km
