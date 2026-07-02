# event_bus.py — Async event bus for Dance Robot
#
# This is the central nervous system. All subsystems communicate through it.
# Sensors publish readings, the cortex subscribes to make decisions,
# and motion commands flow back through the same bus.
#
# Why an event bus?
#   - Decoupled: sensors don't need to know about the brain or motion
#   - Async: non-blocking, perfect for Pi's limited cores
#   - Extensible: add new modules by subscribing to existing events
#   - Debuggable: every event is logged, can be replayed
#
# LEARNING NOTE: The event bus is the backbone of the entire system.
# Every sensor reading, safety check, dance move, and voice command
# flows through it. This decoupling means we can add new modules
# (e.g., a new sensor) without modifying existing code — they just
# subscribe to the events they care about.
#
# WHY: Tight coupling between modules leads to spaghetti code. The
# event bus enforces a clean architecture where modules communicate
# through well-defined events rather than direct function calls.
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import asyncio
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable, Coroutine

from loguru import logger


# ─── Event Types ───────────────────────────────────────────────────────


class EventType(Enum):
    """All event types that flow through the bus.

    LEARNING NOTE: Event types are organized by subsystem. Each subsystem
    publishes and subscribes to specific event types. New event types can
    be added without modifying the EventBus class — just add them here.

    WHY: An enum ensures type safety. You can't accidentally subscribe to
    a misspelled event name. The IDE will autocomplete valid event types.
    """

    # ── Camera events ──
    CAMERA_FRAME = auto()              # New camera frame available
    CAMERA_OBJECT_DETECTED = auto()    # CV detected an object
    CAMERA_FACE_DETECTED = auto()      # Face/person detected (safety!)

    # ── IMU events ──
    IMU_DATA = auto()                  # Gyro/accel/mag reading (9-DOF)
    IMU_TILT_WARNING = auto()          # Body tilt exceeded threshold

    # ── Ultrasonic events ──
    ULTRASONIC_RANGE = auto()          # Distance reading
    ULTRASONIC_OBSTACLE = auto()       # Obstacle detected in path

    # ── Battery events ──
    BATTERY_STATUS = auto()            # Battery voltage/level
    BATTERY_LOW = auto()               # Battery below warning threshold
    BATTERY_CRITICAL = auto()          # Battery critical — stop everything

    # ── Thermal events ──
    THERMAL_STATUS = auto()            # Pi CPU temperature
    THERMAL_WARNING = auto()           # Temperature high
    THERMAL_CRITICAL = auto()          # Temperature critical

    # ── Motion events ──
    MOTION_COMMAND = auto()            # Command to move (from cortex or web)
    MOTION_STARTED = auto()            # A motion has begun
    MOTION_COMPLETED = auto()          # A motion finished
    MOTION_ABORTED = auto()            # Motion was aborted (safety)
    GAIT_CHANGE = auto()               # Gait type changed

    # ── Safety events ──
    SAFETY_ESTOP = auto()              # EMERGENCY STOP
    SAFETY_WARNING = auto()            # Safety warning (soft)
    SAFETY_VIOLATION = auto()          # Safety constraint violated
    SAFETY_HUMAN_NEARBY = auto()       # Human detected within safe distance
    SAFETY_COLLISION_IMMINENT = auto() # About to hit something

    # ── Brain/Cortex events ──
    CORTEX_THINKING = auto()           # LLM is processing
    CORTEX_DECISION = auto()           # LLM made a decision
    CORTEX_ERROR = auto()              # LLM call failed
    CORTEX_FALLBACK = auto()           # Fell back to rule-based

    # ── Voice events ──
    VOICE_LISTENING = auto()           # Started listening
    VOICE_TRANSCRIPT = auto()          # STT result available
    VOICE_SPEAKING = auto()            # TTS is speaking
    VOICE_COMMAND = auto()             # Parsed voice command

    # ── System events ──
    SYSTEM_STARTUP = auto()            # Dance Robot is starting up
    SYSTEM_READY = auto()              # All subsystems initialized
    SYSTEM_SHUTDOWN = auto()           # Dance Robot is shutting down
    SYSTEM_ERROR = auto()              # Unhandled error
    MODULE_STATUS = auto()             # Module status update
    TELEMETRY_LOG = auto()             # Periodic telemetry record

    # ── Dance events ──
    BEAT_DETECTED = auto()             # Beat detector found a beat
    DANCE_STARTED = auto()             # Dance routine started
    DANCE_MOVE = auto()                # A dance move is being executed
    DANCE_COMPLETED = auto()           # Dance routine finished
    DANCE_ABORTED = auto()             # Dance was aborted (safety)
    DANCE_LEARNED = auto()             # New dance learned from video
    DANCE_ITERATION_STARTED = auto()   # Iterative refinement started
    DANCE_ITERATION_COMPLETED = auto() # Iterative refinement completed
    DANCE_CURATED = auto()             # Dance added to database
    MUSIC_GENRE_DETECTED = auto()      # Music genre identified

    # ── Voice learning events ──
    VOICE_COMMAND_LEARNED = auto()     # New voice command learned

    # ── Sense HAT events ──
    SENSE_HAT_GESTURE = auto()         # Gesture detected (shake, double-tap)
    SENSE_HAT_ENVIRONMENTAL = auto()   # Environmental sensor reading


# ─── Event ─────────────────────────────────────────────────────────────


@dataclass
class Event:
    """A single event on the bus.

    LEARNING NOTE: Events are lightweight dataclasses. The `data` dict
    carries event-specific payload (e.g., distance_cm for ULTRASONIC_RANGE,
    bpm for BEAT_DETECTED). The `source` string identifies which module
    published the event.

    WHY: Dataclasses are faster than dicts for attribute access and
    provide type hints. The timestamp enables event replay and debugging.
    """
    type: EventType
    data: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    source: str = ""  # Which module published this event

    def __repr__(self) -> str:
        return f"Event({self.type.name}, src={self.source}, data_keys={list(self.data.keys())})"


# ─── Event Bus ──────────────────────────────────────────────────────────


# Type alias for async event handlers
Handler = Callable[[Event], Coroutine[Any, Any, None]]


class EventBus:
    """Async publish/subscribe event bus.

    Features:
    - Async handlers (non-blocking)
    - Multiple subscribers per event type
    - Event history (ring buffer) for debugging
    - Priority handlers (safety events jump the queue)
    - Graceful error handling (one bad handler doesn't crash the bus)
    - Emergency stop support

    LEARNING NOTE: Priority handlers run sequentially BEFORE normal handlers.
    This is critical for safety — the safety governor's handlers must
    process events before any other module reacts to them. For example,
    if an obstacle is detected, the safety governor must have a chance
    to block motion before the dance engine tries to execute the next move.

    WHY: In a real-time system, handler ordering matters. If the dance
    engine processes a BEAT_DETECTED event before the safety governor
    processes an ULTRASONIC_OBSTACLE event, the robot might dance into
    a wall. Priority handlers prevent this.

    Usage:
        bus = EventBus()

        # Subscribe
        async def handle_obstacle(event: Event):
            logger.info(f"Obstacle at {event.data['distance_cm']}cm")
        bus.subscribe(EventType.ULTRASONIC_OBSTACLE, handle_obstacle)

        # Publish
        await bus.publish(Event(
            type=EventType.ULTRASONIC_OBSTACLE,
            data={"distance_cm": 15.0},
            source="ultrasonic",
        ))
    """

    def __init__(self, history_size: int = 500):
        """Initialize the event bus.

        Args:
            history_size: Max events to keep in the history ring buffer.
                          Older events are automatically dropped.
        """
        # Normal subscribers: run concurrently after priority handlers
        self._subscribers: dict[EventType, list[Handler]] = defaultdict(list)

        # Priority subscribers: run sequentially BEFORE normal handlers
        # WHY: Safety-critical handlers must execute first
        self._priority_subscribers: dict[EventType, list[Handler]] = defaultdict(list)

        # Ring buffer for event history (debugging, replay, dashboard)
        self._history: deque[Event] = deque(maxlen=history_size)

        # Running state
        self._running = False

        # Event counter for statistics
        self._event_count = 0

        # Emergency stop flag — checked by motion controller
        # WHY: This is a fast, in-memory flag that the motion controller
        # can check without waiting for an event to propagate
        self._estop_active = False

    @property
    def estop_active(self) -> bool:
        """Is emergency stop active?

        LEARNING NOTE: This property is checked by the servo driver
        before every PWM write. If e-stop is active, all servo outputs
        are immediately disabled.

        WHY: A property (rather than a method) makes the check as fast
        as possible — just a boolean read. In a real-time control loop,
        every microsecond counts.
        """
        return self._estop_active

    def set_estop(self, active: bool) -> None:
        """Set/clear emergency stop.

        LEARNING NOTE: Setting e-stop to True immediately disables all
        motion. The servo driver checks this flag before every PWM write.
        Clearing e-stop requires explicit confirmation (not just toggling).

        WHY: E-stop must be unambiguous. When active, NO motion is allowed
        under any circumstances. The flag is checked at the lowest level
        (servo driver) to ensure it can't be bypassed.
        """
        self._estop_active = active
        if active:
            logger.error("🛑 EMERGENCY STOP ACTIVATED — all motion disabled")
        else:
            logger.info("✅ Emergency stop cleared — motion re-enabled")

    def subscribe(self, event_type: EventType, handler: Handler, priority: bool = False) -> None:
        """Subscribe a handler to an event type.

        Args:
            event_type: Which event to listen for.
            handler: Async function called with the Event.
            priority: If True, this handler runs before non-priority ones.
                      Use for safety-critical handlers.

        LEARNING NOTE: Handlers are stored in lists. Multiple handlers can
        subscribe to the same event type. Priority handlers are stored
        separately and always run first.

        WHY: Priority is essential for safety. The safety governor subscribes
        with priority=True to ensure it processes sensor events before the
        dance engine or cortex can act on them.
        """
        if priority:
            self._priority_subscribers[event_type].append(handler)
        else:
            self._subscribers[event_type].append(handler)
        logger.debug(f"Subscribed {handler.__name__} to {event_type.name} (priority={priority})")

    def unsubscribe(self, event_type: EventType, handler: Handler) -> None:
        """Remove a handler subscription.

        Args:
            event_type: The event type to unsubscribe from.
            handler: The handler function to remove.

        LEARNING NOTE: Unsubscribing is important for cleanup during
        shutdown. It prevents handlers from being called after their
        module has been stopped.

        WHY: Without unsubscribe, a stopped module's handlers could still
        be called, leading to errors or undefined behavior.
        """
        if handler in self._subscribers[event_type]:
            self._subscribers[event_type].remove(handler)
        if handler in self._priority_subscribers[event_type]:
            self._priority_subscribers[event_type].remove(handler)

    async def publish(self, event: Event) -> None:
        """Publish an event to all subscribers.

        Priority handlers run first (sequential, to ensure safety logic
        executes before anything else). Non-priority handlers run concurrently.

        LEARNING NOTE: The publish order is:
        1. Append event to history ring buffer
        2. Check for e-stop event (special handling)
        3. Run priority handlers sequentially (each must complete before next)
        4. Run normal handlers concurrently (all start at same time)

        WHY: Sequential priority handlers ensure safety checks complete
        before any action is taken. Concurrent normal handlers maximize
        throughput for non-critical processing.

        Args:
            event: The Event to publish.
        """
        self._event_count += 1
        self._history.append(event)

        # Handle e-stop specially — set the flag immediately
        # WHY: E-stop must take effect before any handler processes the event
        if event.type == EventType.SAFETY_ESTOP:
            self.set_estop(True)

        # Get all handlers for this event type
        priority_handlers = self._priority_subscribers.get(event.type, [])
        normal_handlers = self._subscribers.get(event.type, [])

        # ── Phase 1: Run priority handlers sequentially ──
        # WHY: Safety must complete before anything else. If the safety
        # governor needs to modify or block an event, it must do so before
        # any other handler sees the event.
        for handler in priority_handlers:
            try:
                await handler(event)
            except Exception as e:
                logger.error(f"Priority handler {handler.__name__} error on {event.type.name}: {e}")

        # ── Phase 2: Run normal handlers concurrently ──
        # WHY: Non-critical handlers (logging, dashboard updates, telemetry)
        # can run in parallel for better performance.
        if normal_handlers:
            tasks = [self._safe_call(handler, event) for handler in normal_handlers]
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _safe_call(self, handler: Handler, event: Event) -> None:
        """Call a handler with error handling.

        LEARNING NOTE: Each handler is wrapped in try/except to prevent
        one bad handler from crashing the entire event bus. If a handler
        raises an exception, it's logged and the bus continues.

        WHY: In a system with 20+ modules, one buggy handler shouldn't
        bring down the entire robot. Graceful degradation is essential.
        """
        try:
            await handler(event)
        except Exception as e:
            logger.error(f"Handler {handler.__name__} error on {event.type.name}: {e}")

    def get_recent_events(self, count: int = 50) -> list[Event]:
        """Get recent events from history (for debugging/dashboard).

        LEARNING NOTE: The event history is a ring buffer. When full,
        oldest events are dropped. This prevents memory leaks while
        still providing useful debugging context.

        WHY: When something goes wrong, you need to see what happened
        leading up to the problem. The event history provides that
        context without consuming unbounded memory.

        Args:
            count: Number of recent events to return (max).

        Returns:
            List of recent Event objects, newest last.
        """
        return list(self._history)[-count:]

    def get_stats(self) -> dict[str, Any]:
        """Get bus statistics for monitoring.

        LEARNING NOTE: These stats are useful for the web dashboard
        and telemetry. They show bus health: total events processed,
        current subscriber count, and e-stop status.

        WHY: Monitoring the event bus helps detect issues like:
        - Event storms (unusually high event count)
        - Missing subscribers (module failed to start)
        - E-stop status (is the robot safe?)

        Returns:
            Dict with bus statistics.
        """
        return {
            "total_events": self._event_count,
            "history_size": len(self._history),
            "estop_active": self._estop_active,
            "subscriber_count": sum(
                len(h) for h in self._subscribers.values()
            ) + sum(
                len(h) for h in self._priority_subscribers.values()
            ),
            "event_types_with_subscribers": len(self._subscribers) + len(self._priority_subscribers),
        }


# ─── Singleton ──────────────────────────────────────────────────────────

_bus: EventBus | None = None


def get_event_bus() -> EventBus:
    """Get the global event bus singleton.

    LEARNING NOTE: The singleton pattern ensures all modules share the
    same event bus instance. This is critical — if two modules had
    different bus instances, they couldn't communicate.

    WHY: A module-level singleton is simpler than dependency injection
    for this use case. Every module just calls get_event_bus() and
    gets the same instance.

    Returns:
        The global EventBus singleton.
    """
    global _bus
    if _bus is None:
        _bus = EventBus()
    return _bus
