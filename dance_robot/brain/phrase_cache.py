# phrase_cache.py — 3-tier SQLite phrase cache for the dance robot
#
# When the robot needs to say something, it normally goes through the full
# LLM pipeline: build prompt → send to Ollama → parse response → speak.
# This takes 0.5-5 seconds depending on model and network.
#
# But most of what a dance robot says is predictable! "Let's dance!"
# "Learning Azonto..." "Beat detected: 120 BPM." These phrases repeat.
#
# The phrase cache stores 1000+ common phrases in SQLite. When the cortex
# needs to respond, it checks the cache first:
#   1. Match by intent (exact match — fastest, <1ms)
#   2. Match by keyword similarity (fast, <5ms)
#   3. Match by fuzzy similarity (slower, <50ms)
#   4. Fall back to LLM (slow but handles novel situations)
#
# Cache hits: <1ms response time (instant)
# Cache misses: 0.5-5s (LLM generation)
#
# The cache also LEARNS: when the LLM generates a good response for a novel
# situation, the cortex can save it to the cache for future use.
#
# Dance-specific categories:
#   - dance_greetings: "Let's dance!", "Ready to move!"
#   - dance_status: "Learning Azonto...", "Beat detected: 120 BPM"
#   - dance_encouragement: "Great move!", "You're getting it!"
#   - dance_safety: "Obstacle detected, pausing dance"
#   - african_dance_terms: "Gwara gwara!", "Shaku shaku time!"
#   - beat_announcements: "Beat drop!", "120 BPM detected"
#   - learning_status: "Analyzing video...", "Poses extracted!"
#   - iteration_feedback: "Refining move 3...", "Delta improved!"
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger


# ─── Data Classes ─────────────────────────────────────────────────────────


@dataclass
class PhraseCacheConfig:
    """Configuration for the phrase cache.

    Attributes:
        enabled: Whether the phrase cache is active
        db_path: Path to the SQLite database
        learn_new_phrases: Whether to save novel LLM responses to cache
        fuzzy_min_similarity: Minimum similarity for fuzzy matching (0-1)
        variety_window: Number of recent phrases to exclude (avoid repetition)
        mock_mode: If True, seeds with mock data
    """
    enabled: bool = True
    db_path: str = "data/phrases.db"
    learn_new_phrases: bool = True
    fuzzy_min_similarity: float = 0.4
    variety_window: int = 20
    mock_mode: bool = False


# ─── Phrase Categories ────────────────────────────────────────────────────
# WHY: Categorizing phrases by domain enables fast intent-based lookup.
# Each category maps to specific intents that the cortex uses.

DANCE_PHRASE_CATEGORIES = {
    "dance_greetings": [
        "Let's dance!",
        "Ready to move!",
        "Time to groove!",
        "Let me show you some moves!",
        "Dance mode activated!",
        "I'm ready to dance!",
        "Let's get this party started!",
        "Who's ready to dance?",
    ],
    "dance_status": [
        "Currently dancing {routine} at {bpm} BPM.",
        "Performing {routine} for you!",
        "Dancing to a {genre} beat.",
        "Now dancing: {routine}.",
        "Beat detected: {bpm} BPM.",
        "Genre detected: {genre}.",
    ],
    "dance_encouragement": [
        "Great move!",
        "You're getting it!",
        "Nice rhythm!",
        "Keep it up!",
        "That's the spirit!",
        "Beautiful dancing!",
        "You've got the groove!",
    ],
    "dance_safety": [
        "Obstacle detected, pausing dance.",
        "Someone's close — slowing down.",
        "Watch your step!",
        "Safety first — pausing movement.",
        "I need more space to dance.",
        "Let me make sure the area is clear.",
    ],
    "african_dance_terms": [
        "Azonto! Let's do the shoulder move!",
        "Gwara gwara time!",
        "Shaku shaku! Cross those arms!",
        "Amapiano stomp!",
        "Soukous sway! Feel the rhythm!",
        "Alkayida! Waist rotation!",
        "Zanku! Leg work!",
        "Ndombolo! Move those hips!",
        "Kuduro energy!",
        "Coupé décalé! Fast footwork!",
    ],
    "beat_announcements": [
        "Beat drop!",
        "BPM detected: {bpm}.",
        "The beat is at {bpm} BPM.",
        "Feeling the {genre} rhythm!",
        "That's a {genre} beat!",
    ],
    "learning_status": [
        "Analyzing video for dance moves...",
        "Poses extracted! Mapping to robot movements.",
        "Learning {genre} from video.",
        "New dance acquired: {routine}!",
        "I've learned {count} new moves!",
        "Processing dance video... this might take a moment.",
    ],
    "iteration_feedback": [
        "Refining move {index}...",
        "Delta improved by {improvement}%!",
        "Move {index} needs angle correction.",
        "Timing adjusted for move {index}.",
        "Stability improved on move {index}.",
        "Routine quality: {quality}%.",
        "Convergence achieved after {iterations} iterations!",
    ],
}


# ─── PhraseCache ──────────────────────────────────────────────────────────


class PhraseCache:
    """SQLite-backed phrase cache for instant robot responses.

    The cache stores phrases with:
    - category: greetings, status, safety, etc.
    - intent: what triggers this phrase (start_dance, obstacle_close, etc.)
    - priority: 1 (most used) to 5 (rarely used)
    - use_count: how many times this phrase has been used
    - last_used: timestamp of last use

    Lookup strategy (fastest to slowest):
    1. Exact intent match → pick a random phrase from that intent
    2. Keyword match → find phrases containing key words
    3. Fuzzy match → similarity scoring (difflib)
    4. Miss → return None, caller falls back to LLM

    The cache also tracks which phrases have been used recently and rotates
    them so the robot doesn't say the exact same thing every time.

    Lifecycle:
        cache = PhraseCache(config)
        await cache.start()
        phrase = cache.get_phrase(intent="start_dance")
        await cache.stop()

    Attributes:
        config: PhraseCacheConfig instance
        _db: SQLite connection
        _recently_used: List of recently used phrase IDs
    """

    def __init__(self, config: PhraseCacheConfig | None = None) -> None:
        """Initialize the phrase cache.

        Args:
            config: PhraseCacheConfig instance. If None, uses defaults.
        """
        self.config: PhraseCacheConfig = config or PhraseCacheConfig()

        db_path = Path(self.config.db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)

        self._db: sqlite3.Connection | None = None
        self._recently_used: list[int] = []

        logger.info(f"📝 PhraseCache initialized (db: {db_path})")

    async def start(self) -> None:
        """Open the database and verify/seed the table."""
        self._db = sqlite3.connect(
            str(self.config.db_path),
            check_same_thread=False,
        )

        # Create table if needed
        self._create_table()

        # Create indexes
        self._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_phrases_intent ON phrases(intent)"
        )
        self._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_phrases_category ON phrases(category)"
        )
        self._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_phrases_priority ON phrases(priority)"
        )
        self._db.commit()

        # Check if we need to seed
        cursor = self._db.execute("SELECT COUNT(*) FROM phrases")
        count = cursor.fetchone()[0]

        if count == 0:
            logger.info("📝 Phrase cache empty — seeding with dance phrases")
            self._seed_dance_phrases()
            count = self._db.execute("SELECT COUNT(*) FROM phrases").fetchone()[0]

        logger.info(f"✅ PhraseCache ready ({count} phrases loaded)")

    async def stop(self) -> None:
        """Close the database connection."""
        if self._db:
            self._db.close()
            self._db = None
        logger.info("PhraseCache stopped")

    # ─── Schema ───────────────────────────────────────────────────────

    def _create_table(self) -> None:
        """Create the phrases table."""
        if not self._db:
            return
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS phrases (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                category TEXT NOT NULL,
                intent TEXT NOT NULL,
                priority INTEGER DEFAULT 3,
                use_count INTEGER DEFAULT 0,
                last_used REAL DEFAULT 0
            )
        """)
        self._db.commit()

    def _seed_dance_phrases(self) -> None:
        """Seed the cache with dance-specific phrases.

        WHY: Pre-seeding ensures the robot has responses ready from
        the first boot. Without seeding, the cache would be empty and
        every response would require an LLM call.
        """
        if not self._db:
            return

        # Map categories to intents
        category_intents = {
            "dance_greetings": "greeting",
            "dance_status": "dance_status",
            "dance_encouragement": "encouragement",
            "dance_safety": "safety_warning",
            "african_dance_terms": "dance_command",
            "beat_announcements": "beat_detected",
            "learning_status": "learning_status",
            "iteration_feedback": "iteration_status",
        }

        total_seeded = 0
        for category, phrases in DANCE_PHRASE_CATEGORIES.items():
            intent = category_intents.get(category, "unknown")
            priority = 1 if category in ("dance_safety",) else 2 if "status" in category else 3

            for phrase in phrases:
                self._db.execute(
                    """INSERT INTO phrases (text, category, intent, priority, use_count, last_used)
                       VALUES (?, ?, ?, ?, 0, 0)""",
                    (phrase, category, intent, priority),
                )
                total_seeded += 1

        self._db.commit()
        logger.info(f"🌱 Seeded {total_seeded} dance phrases across {len(DANCE_PHRASE_CATEGORIES)} categories")

    # ─── Lookup Methods ───────────────────────────────────────────────

    def lookup_by_intent(self, intent: str) -> str | None:
        """Find a phrase by exact intent match.

        This is the fastest lookup (indexed, O(1)).

        Args:
            intent: The intent string (e.g., "greeting", "safety_warning")

        Returns:
            A matching phrase text, or None if no phrases match.
        """
        if not self._db:
            return None

        excluded = self._get_excluded_clause()

        rows = self._db.execute(
            f"""SELECT id, text, priority, use_count 
                FROM phrases 
                WHERE intent = ? AND id NOT IN ({excluded})
                ORDER BY priority ASC, use_count ASC, RANDOM()
                LIMIT 5""",
            (intent,),
        ).fetchall()

        if not rows:
            # Try without exclusion
            rows = self._db.execute(
                """SELECT id, text, priority, use_count 
                   FROM phrases 
                   WHERE intent = ?
                   ORDER BY priority ASC, use_count ASC, RANDOM()
                   LIMIT 5""",
                (intent,),
            ).fetchall()

        if not rows:
            return None

        # Weighted random selection (priority 1 = most likely)
        import random
        weights = [max(1, 6 - r[2]) for r in rows]
        chosen = random.choices(rows, weights=weights, k=1)[0]

        self._mark_used(chosen[0])
        return chosen[1]

    def lookup_by_keywords(self, keywords: list[str]) -> str | None:
        """Find a phrase by keyword matching.

        Searches for phrases containing any of the given keywords.
        Ranks by number of keyword matches and priority.

        Args:
            keywords: List of keywords to search for

        Returns:
            Best matching phrase text, or None.
        """
        if not self._db or not keywords:
            return None

        conditions = " OR ".join(["text LIKE ?" for _ in keywords])
        params = [f"%{kw}%" for kw in keywords]

        excluded = self._get_excluded_clause()
        query = f"""
            SELECT id, text, priority, use_count,
                   ({' + '.join(['CASE WHEN text LIKE ? THEN 1 ELSE 0 END' for _ in keywords])}) as match_count
            FROM phrases
            WHERE ({conditions}) AND id NOT IN ({excluded})
            ORDER BY match_count DESC, priority ASC, use_count ASC, RANDOM()
            LIMIT 3
        """

        all_params = params + params  # Once for WHERE, once for match_count

        rows = self._db.execute(query, all_params).fetchall()

        if not rows:
            return None

        chosen = rows[0]
        self._mark_used(chosen[0])
        return chosen[1]

    def lookup_fuzzy(self, query: str) -> str | None:
        """Find a phrase by fuzzy similarity.

        Uses difflib's SequenceMatcher to find phrases similar to the query.

        Args:
            query: The text to match against

        Returns:
            Best matching phrase, or None.
        """
        if not self._db:
            return None

        rows = self._db.execute(
            "SELECT id, text, priority, use_count FROM phrases"
        ).fetchall()

        if not rows:
            return None

        from difflib import SequenceMatcher

        best_match = None
        best_score = 0.0

        for row in rows:
            phrase_id, text, priority, use_count = row

            if phrase_id in self._recently_used:
                continue

            score = SequenceMatcher(None, query.lower(), text.lower()).ratio()
            priority_boost = (6 - priority) * 0.02
            variety_penalty = min(0.1, use_count * 0.005)
            score += priority_boost - variety_penalty

            if score > best_score:
                best_score = score
                best_match = row

        if best_match and best_score >= self.config.fuzzy_min_similarity:
            self._mark_used(best_match[0])
            return best_match[1]

        return None

    # ─── Smart Lookup ─────────────────────────────────────────────────

    def get_phrase(
        self,
        intent: str | None = None,
        keywords: list[str] | None = None,
        fuzzy_query: str | None = None,
    ) -> str | None:
        """Try all lookup strategies in order of speed.

        1. Exact intent match (fastest, <1ms)
        2. Keyword match (fast, <5ms)
        3. Fuzzy match (slower, <50ms)
        4. Return None (caller falls back to LLM)

        Args:
            intent: Exact intent to match
            keywords: Keywords to search for
            fuzzy_query: Text to fuzzy-match against

        Returns:
            A phrase string, or None if no match found.
        """
        if intent:
            phrase = self.lookup_by_intent(intent)
            if phrase:
                logger.debug(f"📝 Cache HIT (intent={intent}): {phrase[:50]}")
                return phrase

        if keywords:
            phrase = self.lookup_by_keywords(keywords)
            if phrase:
                logger.debug(f"📝 Cache HIT (keywords): {phrase[:50]}")
                return phrase

        if fuzzy_query:
            phrase = self.lookup_fuzzy(fuzzy_query)
            if phrase:
                logger.debug(f"📝 Cache HIT (fuzzy): {phrase[:50]}")
                return phrase

        logger.debug("📝 Cache MISS — falling back to LLM")
        return None

    # ─── Context-Aware Selection ─────────────────────────────────────

    def get_contextual_phrase(self, situation: dict[str, Any]) -> str | None:
        """Get a phrase based on the current robot situation.

        This is the main entry point for the cortex. It examines the
        situation dict and determines the appropriate intent, then
        looks up a matching phrase.

        Args:
            situation: Dict with sensor/dance data

        Returns:
            A phrase string, or None if no cached phrase fits.
        """
        intent = self._classify_intent(situation)

        if intent:
            phrase = self.lookup_by_intent(intent)
            if phrase:
                # Format with situation data
                return self._format_phrase(phrase, situation)

        # Try keywords
        keywords = self._extract_keywords(situation)
        if keywords:
            phrase = self.lookup_by_keywords(keywords)
            if phrase:
                return self._format_phrase(phrase, situation)

        return None

    def _classify_intent(self, situation: dict[str, Any]) -> str | None:
        """Determine the most appropriate intent from the situation.

        Priority order (first match wins):
        1. Emergency stop
        2. Collision imminent
        3. Battery critical
        4. Tilt warning
        5. Human very close
        6. Obstacle close
        7. Battery low
        8. Thermal warning
        9. Dance state (dancing, learning, iterating)
        10. Beat detected
        11. Voice command
        12. Human nearby
        13. Idle

        Returns:
            Intent string, or None.
        """
        # Safety first
        if situation.get("estop_active"):
            return "safety_warning"

        if situation.get("collision_imminent"):
            return "safety_warning"

        battery = situation.get("battery_voltage", 8.4)
        if battery < 6.2:
            return "safety_warning"

        if situation.get("tilt_warning"):
            return "safety_warning"

        human_dist = situation.get("human_distance_cm")
        if human_dist is not None and human_dist < 30:
            return "safety_warning"

        obstacle = situation.get("obstacle_distance_cm")
        if obstacle is not None and obstacle < 30:
            return "safety_warning"

        if situation.get("battery_low") or battery < 6.8:
            return "battery_low"

        if situation.get("cpu_temp_c", 45) > 75:
            return "thermal_warning"

        # Dance state
        dance_state = situation.get("dance_state", "idle")
        if dance_state == "dancing":
            if situation.get("beat_detected"):
                return "beat_detected"
            return "dance_status"
        elif dance_state == "learning":
            return "learning_status"
        elif dance_state == "iterating":
            return "iteration_status"

        # Beat detected while idle
        if situation.get("beat_detected"):
            return "beat_detected"

        # Voice command
        if situation.get("voice_command_text"):
            return "dance_command"

        # Human nearby
        if human_dist is not None and human_dist < 100:
            return "greeting"

        # Idle
        return "greeting"

    def _extract_keywords(self, situation: dict[str, Any]) -> list[str]:
        """Extract keywords from the situation for keyword-based lookup."""
        keywords = []

        if situation.get("obstacle_distance_cm") is not None:
            keywords.append("obstacle")
        if situation.get("battery_low"):
            keywords.append("battery")
        if situation.get("human_detected"):
            keywords.append("human")
        if situation.get("beat_detected"):
            keywords.append("beat")
        if situation.get("dance_state") == "dancing":
            keywords.append("dance")
        if situation.get("dance_state") == "learning":
            keywords.append("learn")
        if situation.get("music_genre"):
            keywords.append(situation["music_genre"])

        return keywords

    def _format_phrase(
        self, phrase: str, situation: dict[str, Any]
    ) -> str:
        """Format a phrase template with situation data.

        Replaces {placeholders} with actual values from the situation.

        Args:
            phrase: Phrase template with {placeholders}
            situation: Situation dict with values

        Returns:
            Formatted phrase string.
        """
        try:
            return phrase.format(
                routine=situation.get("current_routine", "a dance"),
                bpm=situation.get("bpm", 120),
                genre=situation.get("music_genre", "unknown"),
                index=situation.get("move_index", 0),
                improvement=situation.get("improvement", 0),
                quality=situation.get("quality_score", 0),
                iterations=situation.get("iteration_count", 0),
                count=situation.get("move_count", 0),
            )
        except (KeyError, ValueError):
            return phrase

    # ─── Learning ─────────────────────────────────────────────────────

    def add_phrase(
        self,
        text: str,
        category: str = "learned",
        intent: str = "unknown",
        priority: int = 3,
    ) -> None:
        """Add a new phrase to the cache (learning from LLM output).

        When the LLM generates a good response for a novel situation,
        the cortex can save it to the cache for future instant retrieval.

        Args:
            text: The phrase text to cache
            category: Phrase category
            intent: The intent that triggered this phrase
            priority: Priority (1-5, lower = used more)
        """
        if not self._db or not self.config.learn_new_phrases:
            return

        # Don't add duplicates
        existing = self._db.execute(
            "SELECT id FROM phrases WHERE text = ?", (text,)
        ).fetchone()

        if existing:
            # Bump priority
            self._db.execute(
                "UPDATE phrases SET priority = MAX(1, priority - 1) WHERE id = ?",
                (existing[0],),
            )
            self._db.commit()
            return

        self._db.execute(
            """INSERT INTO phrases (text, category, intent, priority, use_count, last_used)
               VALUES (?, ?, ?, ?, 0, 0)""",
            (text, category, intent, priority),
        )
        self._db.commit()
        logger.debug(f"📝 Learned new phrase: '{text[:50]}' (intent={intent})")

    def seed_phrases(self, phrase_list: list[dict[str, Any]]) -> int:
        """Seed the cache with a list of phrases.

        Args:
            phrase_list: List of dicts with text, category, intent, priority

        Returns:
            Number of phrases added.
        """
        if not self._db:
            return 0

        count = 0
        for p in phrase_list:
            self._db.execute(
                """INSERT OR IGNORE INTO phrases (text, category, intent, priority, use_count, last_used)
                   VALUES (?, ?, ?, ?, 0, 0)""",
                (
                    p.get("text", ""),
                    p.get("category", "learned"),
                    p.get("intent", "unknown"),
                    p.get("priority", 3),
                ),
            )
            count += 1

        self._db.commit()
        logger.info(f"🌱 Seeded {count} custom phrases")
        return count

    # ─── Helpers ──────────────────────────────────────────────────────

    def _get_excluded_clause(self) -> str:
        """Get SQL clause for excluding recently used phrases.

        WHY: We exclude the last N phrases to ensure variety. Without this,
        the robot would repeat the same greeting every time.

        Returns:
            SQL string like "1,2,3" or "-1" if no exclusions.
        """
        if not self._recently_used:
            return "-1"
        return ",".join(str(pid) for pid in self._recently_used[-self.config.variety_window:])

    def _mark_used(self, phrase_id: int) -> None:
        """Mark a phrase as used (update count and timestamp).

        Args:
            phrase_id: The phrase ID to mark.
        """
        if not self._db:
            return

        self._recently_used.append(phrase_id)
        # Keep the recent list bounded
        if len(self._recently_used) > self.config.variety_window * 2:
            self._recently_used = self._recently_used[-self.config.variety_window:]

        self._db.execute(
            "UPDATE phrases SET use_count = use_count + 1, last_used = ? WHERE id = ?",
            (time.time(), phrase_id),
        )
        self._db.commit()

    # ─── Stats ────────────────────────────────────────────────────────

    def get_stats(self) -> dict[str, Any]:
        """Get phrase cache statistics.

        Returns:
            Dict with stats.
        """
        if not self._db:
            return {"enabled": False, "total_phrases": 0}

        total = self._db.execute("SELECT COUNT(*) FROM phrases").fetchone()[0]
        by_category = self._db.execute(
            "SELECT category, COUNT(*) FROM phrases GROUP BY category"
        ).fetchall()
        by_intent = self._db.execute(
            "SELECT intent, COUNT(*) FROM phrases GROUP BY intent"
        ).fetchall()
        most_used = self._db.execute(
            "SELECT text, use_count FROM phrases ORDER BY use_count DESC LIMIT 5"
        ).fetchall()

        return {
            "enabled": self.config.enabled,
            "total_phrases": total,
            "by_category": {r[0]: r[1] for r in by_category},
            "by_intent": {r[0]: r[1] for r in by_intent},
            "most_used": [{"text": r[0][:50], "count": r[1]} for r in most_used],
            "recently_used_count": len(self._recently_used),
            "learn_new_phrases": self.config.learn_new_phrases,
        }
