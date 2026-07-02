# test_event_bus.py — Event bus tests
#
# Tests async pub/sub, priority handlers, event history, e-stop,
# and error resilience.
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import asyncio

import pytest
from dance_robot.event_bus import Event, EventBus, EventType, get_event_bus


class TestEventBus:
    """Core event bus functionality."""

    @pytest.mark.asyncio
    async def test_publish_and_subscribe(self, event_bus):
        received = []

        async def handler(event: Event):
            received.append(event)

        event_bus.subscribe(EventType.SYSTEM_READY, handler)
        await event_bus.publish(Event(
            type=EventType.SYSTEM_READY,
            data={"status": "ok"},
            source="test",
        ))

        assert len(received) == 1
        assert received[0].type == EventType.SYSTEM_READY
        assert received[0].data["status"] == "ok"
        assert received[0].source == "test"

    @pytest.mark.asyncio
    async def test_multiple_subscribers(self, event_bus):
        results = []

        async def handler_a(event): results.append("a")
        async def handler_b(event): results.append("b")

        event_bus.subscribe(EventType.MOTION_STARTED, handler_a)
        event_bus.subscribe(EventType.MOTION_STARTED, handler_b)
        await event_bus.publish(Event(type=EventType.MOTION_STARTED))

        assert "a" in results
        assert "b" in results

    @pytest.mark.asyncio
    async def test_priority_handlers_run_first(self, event_bus):
        order = []

        async def normal_handler(event):
            await asyncio.sleep(0.01)  # Small delay
            order.append("normal")

        async def priority_handler(event):
            order.append("priority")

        event_bus.subscribe(EventType.DANCE_STARTED, normal_handler, priority=False)
        event_bus.subscribe(EventType.DANCE_STARTED, priority_handler, priority=True)
        await event_bus.publish(Event(type=EventType.DANCE_STARTED))

        assert order[0] == "priority"
        assert "normal" in order

    @pytest.mark.asyncio
    async def test_unsubscribe(self, event_bus):
        received = []

        async def handler(event): received.append(event)

        event_bus.subscribe(EventType.BEAT_DETECTED, handler)
        event_bus.unsubscribe(EventType.BEAT_DETECTED, handler)
        await event_bus.publish(Event(type=EventType.BEAT_DETECTED))

        assert len(received) == 0

    @pytest.mark.asyncio
    async def test_handler_error_does_not_crash_bus(self, event_bus):
        async def bad_handler(event):
            raise RuntimeError("test error")

        async def good_handler(event):
            pass  # Should still be called

        event_bus.subscribe(EventType.SYSTEM_ERROR, bad_handler)
        event_bus.subscribe(EventType.SYSTEM_ERROR, good_handler)
        # Should not raise
        await event_bus.publish(Event(type=EventType.SYSTEM_ERROR))

    @pytest.mark.asyncio
    async def test_event_history(self, event_bus):
        for i in range(10):
            await event_bus.publish(Event(
                type=EventType.BEAT_DETECTED,
                data={"beat": i},
            ))

        history = event_bus.get_recent_events(5)
        assert len(history) == 5
        assert history[-1].data["beat"] == 9

    @pytest.mark.asyncio
    async def test_estop(self, event_bus):
        assert event_bus.estop_active is False

        await event_bus.publish(Event(type=EventType.SAFETY_ESTOP))
        assert event_bus.estop_active is True

        event_bus.set_estop(False)
        assert event_bus.estop_active is False

    def test_get_stats(self, event_bus):
        stats = event_bus.get_stats()
        assert "total_events" in stats
        assert "history_size" in stats
        assert "estop_active" in stats
        assert "subscriber_count" in stats

    @pytest.mark.asyncio
    async def test_event_repr(self):
        event = Event(
            type=EventType.DANCE_LEARNED,
            data={"dance": "Azonto"},
            source="learner",
        )
        repr_str = repr(event)
        assert "DANCE_LEARNED" in repr_str
        assert "learner" in repr_str


class TestEventTypes:
    """All event types are defined."""

    def test_dance_event_types_exist(self):
        assert EventType.DANCE_STARTED is not None
        assert EventType.DANCE_MOVE is not None
        assert EventType.DANCE_COMPLETED is not None
        assert EventType.DANCE_ABORTED is not None
        assert EventType.DANCE_LEARNED is not None
        assert EventType.DANCE_ITERATION_STARTED is not None
        assert EventType.DANCE_ITERATION_COMPLETED is not None
        assert EventType.DANCE_CURATED is not None

    def test_sense_hat_event_types_exist(self):
        assert EventType.SENSE_HAT_GESTURE is not None
        assert EventType.SENSE_HAT_ENVIRONMENTAL is not None

    def test_voice_event_types_exist(self):
        assert EventType.VOICE_COMMAND_LEARNED is not None
        assert EventType.MUSIC_GENRE_DETECTED is not None


class TestSingleton:
    """Event bus singleton."""

    def test_get_event_bus_returns_same_instance(self):
        bus1 = get_event_bus()
        bus2 = get_event_bus()
        assert bus1 is bus2
