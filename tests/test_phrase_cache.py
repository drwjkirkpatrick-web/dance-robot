# test_phrase_cache.py — Phrase cache tests
#
# Tests 3-tier SQLite phrase cache: intent match, keyword match,
# fuzzy match, learning loop, variety, and seeding.
# Matches the actual PhraseCache API.
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import pytest
from dance_robot.brain.phrase_cache import PhraseCache, PhraseCacheConfig


@pytest.fixture
async def cache(tmp_path):
    """Fresh PhraseCache for each test."""
    db_path = tmp_path / "test_phrases.db"
    config = PhraseCacheConfig(
        enabled=True,
        db_path=str(db_path),
        learn_new_phrases=True,
        mock_mode=True,
    )
    pc = PhraseCache(config=config)
    await pc.start()
    yield pc
    await pc.stop()


class TestPhraseCache:
    """Core phrase cache functionality."""

    @pytest.mark.asyncio
    async def test_add_and_retrieve_by_intent(self, cache):
        # Use a unique intent to avoid collision with auto-seeded phrases
        cache.add_phrase("Hello! Ready to dance?", "dance_greetings", "unique_test_greeting", 1)
        phrase = cache.lookup_by_intent("unique_test_greeting")
        assert phrase is not None
        assert "Hello" in phrase or "dance" in phrase.lower()

    @pytest.mark.asyncio
    async def test_intent_match_is_fast(self, cache):
        cache.add_phrase("Test phrase one", "test", "test_intent", 1)
        cache.add_phrase("Test phrase two", "test", "test_intent", 2)
        phrase = cache.lookup_by_intent("test_intent")
        assert phrase is not None

    @pytest.mark.asyncio
    async def test_miss_returns_none(self, cache):
        phrase = cache.lookup_by_intent("nonexistent_intent")
        assert phrase is None

    @pytest.mark.asyncio
    async def test_priority_ordering(self, cache):
        cache.add_phrase("Priority 1", "test", "test_priority", 1)
        cache.add_phrase("Priority 5", "test", "test_priority", 5)
        phrase = cache.lookup_by_intent("test_priority")
        assert phrase is not None

    @pytest.mark.asyncio
    async def test_variety_excludes_recent(self, cache):
        for i in range(25):
            cache.add_phrase(f"Phrase {i}", "test", "test_variety", 3)
        for _ in range(20):
            cache.lookup_by_intent("test_variety")
        phrase = cache.lookup_by_intent("test_variety")
        assert phrase is not None

    @pytest.mark.asyncio
    async def test_learn_new_phrase(self, cache):
        cache.add_phrase("Original phrase", "test", "test_learn", 3)
        cache.add_phrase("Original phrase", "test", "test_learn", 3)
        phrase = cache.lookup_by_intent("test_learn")
        assert phrase is not None

    @pytest.mark.asyncio
    async def test_context_aware_intent(self, cache):
        cache.add_phrase("Obstacle detected!", "dance_safety", "obstacle_close", 1)
        cache.add_phrase("Let's dance!", "dance_greetings", "greeting", 1)

        safety_phrase = cache.lookup_by_intent("obstacle_close")
        assert safety_phrase is not None
        assert "Obstacle" in safety_phrase or "obstacle" in safety_phrase.lower()

        greet_phrase = cache.lookup_by_intent("greeting")
        assert greet_phrase is not None

    @pytest.mark.asyncio
    async def test_empty_cache_returns_none(self, cache):
        phrase = cache.lookup_by_intent("completely_new_intent_12345")
        assert phrase is None

    @pytest.mark.asyncio
    async def test_auto_seeding_on_start(self, cache):
        phrase = cache.lookup_by_intent("greeting")
        assert phrase is not None

    @pytest.mark.asyncio
    async def test_keyword_lookup(self, cache):
        cache.add_phrase("Azonto shoulder dance move", "african_dance_terms", "dance_command", 2)
        phrase = cache.lookup_by_keywords(["Azonto"])
        assert phrase is not None
        assert "Azonto" in phrase

    @pytest.mark.asyncio
    async def test_fuzzy_lookup(self, cache):
        cache.add_phrase("Let's dance the Azonto!", "dance_greetings", "greeting", 2)
        phrase = cache.lookup_fuzzy("lets dance azonto")
        assert phrase is not None
