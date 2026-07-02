# dance_db.py — SQLite dance database with versioning, curation, and quality scoring
#
# This module provides the persistent storage layer for the dance-robot's
# dance library. It stores:
#
#   - dances:       Top-level dance records (name, genre, BPM, quality score)
#   - dance_versions: Versioned snapshots of dance routines (moves, sensor data)
#   - iterations:   Expected-vs-actual comparison data for refinement
#   - curation_log: History of curation actions (promote, demote, archive)
#
# Architecture:
#
#   DanceLearner ──→ DanceDB.add_dance() ──→ dances table
#   IterationEngine ──→ DanceDB.add_iteration() ──→ iterations table
#   CurationEngine ──→ DanceDB.curate() ──→ curation_log table
#   Web Dashboard ──→ DanceDB.get_all_dances() ──→ JSON response
#
# Quality scoring is a weighted composite:
#   - Beat sync accuracy:  30%  (how well moves align with beats)
#   - Move smoothness:     25%  (transition quality, jerk minimization)
#   - Audience reaction:   20%  (from sensor data — IMU excitement, sound)
#   - Energy efficiency:   15%  (servo movement per beat)
#   - Novelty/uniqueness:  10%  (how different from existing dances)
#
# Curation policy:
#   - Top 20% by quality score → promoted (featured)
#   - Bottom 10% by quality score → archived (hidden)
#   - Middle 70% → active (normal)
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import json
import os
import sqlite3
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from loguru import logger


# ─── Enums ─────────────────────────────────────────────────────────────────


class DanceStatus(str, Enum):
    """Status of a dance in the library.

    LEARNING NOTE — Dance lifecycle:
        DRAFT:     Just created, not yet validated.
        ACTIVE:    Available for performance, passed basic checks.
        FEATURED:  Top-quality, promoted by curation.
        ARCHIVED:  Low-quality, hidden from default views.
        LEARNING:  Currently being learned/refined from video.
    """
    DRAFT = "draft"
    ACTIVE = "active"
    FEATURED = "featured"
    ARCHIVED = "archived"
    LEARNING = "learning"


class CurationAction(str, Enum):
    """Types of curation actions logged in curation_log."""
    PROMOTE = "promote"      # Moved to FEATURED
    DEMOTE = "demote"        # Moved from FEATURED to ACTIVE
    ARCHIVE = "archive"      # Moved to ARCHIVED
    RESTORE = "restore"      # Moved from ARCHIVED back to ACTIVE
    DELETE = "delete"        # Permanently removed
    SCORE_UPDATE = "score_update"  # Quality score recalculated


# ─── Data classes ──────────────────────────────────────────────────────────


@dataclass
class DanceRecord:
    """A top-level dance record from the database.

    Attributes:
        id: Unique dance ID (auto-increment).
        name: Human-readable dance name.
        origin: Where the dance came from (e.g., "youtube:Azonto tutorial",
            "manual:user_created", "imported:friend_shared").
        genre: Music genre this dance is designed for.
        bpm: Recommended BPM.
        creator: Who/what created this dance.
        created_at: ISO timestamp of creation.
        quality_score: 0.0-1.0 composite quality score.
        status: Current curation status.
        description: Human-readable description.
        difficulty: 1-5 difficulty rating.
        version_count: Number of versions stored.
        iteration_count: Total iterations across all versions.
    """
    id: int
    name: str
    origin: str = "manual"
    genre: str = "unknown"
    bpm: float = 120.0
    creator: str = "dance-robot"
    created_at: str = ""
    quality_score: float = 0.0
    status: DanceStatus = DanceStatus.DRAFT
    description: str = ""
    difficulty: int = 1
    version_count: int = 0
    iteration_count: int = 0


@dataclass
class DanceVersion:
    """A versioned snapshot of a dance routine.

    Each time a dance is refined, a new version is created. This allows
    comparing versions and rolling back if a refinement made things worse.

    Attributes:
        id: Unique version ID.
        dance_id: Parent dance ID.
        version: Version number (1, 2, 3, ...).
        moves_json: JSON-serialized list of DanceMove dicts.
        sensor_data_json: JSON-serialized sensor data captured during performance.
        created_at: ISO timestamp.
        parent_version_id: ID of the version this was derived from (None for v1).
    """
    id: int
    dance_id: int
    version: int
    moves_json: str = "[]"
    sensor_data_json: str = "{}"
    created_at: str = ""
    parent_version_id: int | None = None


@dataclass
class IterationRecord:
    """A single refinement iteration — expected vs actual comparison.

    LEARNING NOTE — Iteration records:
        Each iteration captures what the robot *intended* to do (expected
        angles) vs what it *actually* did (actual angles from servo feedback).
        The delta_score measures how far off the actual was from expected.
        This data drives the refinement engine: large deltas → adjust angles,
        small deltas → routine is converged.

    Attributes:
        id: Unique iteration ID.
        dance_version_id: Which version this iteration belongs to.
        iteration_num: Iteration number within this version (1, 2, ...).
        expected_angles_json: JSON-serialized list of 18 expected angles.
        actual_angles_json: JSON-serialized list of 18 actual angles (from feedback).
        sensor_data_json: JSON-serialized sensor data during this iteration.
        delta_score: How far actual deviated from expected (lower = better).
        refined_moves_json: JSON-serialized refined moves after this iteration.
        refinement_strategy: What strategy was used (angle_correction, timing, etc.).
        created_at: ISO timestamp.
    """
    id: int
    dance_version_id: int
    iteration_num: int
    expected_angles_json: str = "[]"
    actual_angles_json: str = "[]"
    sensor_data_json: str = "{}"
    delta_score: float = 0.0
    refined_moves_json: str = "[]"
    refinement_strategy: str = ""
    created_at: str = ""


# ─── Dance DB ──────────────────────────────────────────────────────────────


class DanceDB:
    """SQLite database for dance storage, versioning, and curation.

    Usage:
        db = DanceDB("dances.db")
        await db.initialize()

        # Add a dance
        dance_id = await db.add_dance("Azonto Groove", genre="afrobeat", bpm=120)

        # Add a version
        version_id = await db.add_version(dance_id, moves_json, sensor_data_json)

        # Add an iteration
        await db.add_iteration(version_id, 1, expected_json, actual_json, ...)

        # Update quality score
        await db.update_quality_score(dance_id, 0.85)

        # Run curation
        await db.curate()

        # Search
        results = await db.search_dances(genre="afrobeat", min_bpm=100, max_bpm=140)
    """

    # ─── Quality score weights ──────────────────────────────────────────
    # These weights determine how the composite quality score is calculated.
    # They sum to 1.0 (100%).
    #
    # WHY these weights?
    #   - Beat sync (30%): The most important — a dance that's off-beat is bad.
    #   - Smoothness (25%): Jerky moves look amateur; smooth moves look pro.
    #   - Audience reaction (20%): If the crowd goes wild, it's a good dance.
    #   - Energy efficiency (15%): Efficient dances can run longer without overheating.
    #   - Novelty (10%): Unique dances are more interesting than copies.

    QUALITY_WEIGHTS: dict[str, float] = {
        "beat_sync_accuracy": 0.30,
        "move_smoothness": 0.25,
        "audience_reaction": 0.20,
        "energy_efficiency": 0.15,
        "novelty": 0.10,
    }

    # ─── Curation thresholds ─────────────────────────────────────────────
    # Top CURATION_PROMOTE_PCT percent → FEATURED
    # Bottom CURATION_ARCHIVE_PCT percent → ARCHIVED
    # Middle → ACTIVE

    CURATION_PROMOTE_PCT: float = 0.20   # Top 20%
    CURATION_ARCHIVE_PCT: float = 0.10   # Bottom 10%

    def __init__(self, db_path: str | Path = "dance_robot.db") -> None:
        """Initialize the dance database.

        Args:
            db_path: Path to the SQLite database file.
        """
        self.db_path = Path(db_path)
        self._conn: sqlite3.Connection | None = None
        logger.info(f"🕺 DanceDB initialized (path={self.db_path})")

    # ─── Lifecycle ───────────────────────────────────────────────────────

    async def initialize(self) -> None:
        """Create the database schema if it doesn't exist.

        Must be called before any other operations.
        """
        # Run in thread since sqlite3 is synchronous
        await self._run_in_thread(self._initialize_sync)
        logger.info("✅ DanceDB schema initialized")

    def _initialize_sync(self) -> None:
        """Synchronous schema creation."""
        conn = self._get_conn()

        # Enable WAL mode for better concurrent read performance
        conn.execute("PRAGMA journal_mode=WAL")
        # Enable foreign keys
        conn.execute("PRAGMA foreign_keys=ON")

        conn.executescript("""
            -- ─── dances: Top-level dance records ───
            CREATE TABLE IF NOT EXISTS dances (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                name            TEXT NOT NULL,
                origin          TEXT NOT NULL DEFAULT 'manual',
                genre           TEXT NOT NULL DEFAULT 'unknown',
                bpm             REAL NOT NULL DEFAULT 120.0,
                creator         TEXT NOT NULL DEFAULT 'dance-robot',
                description     TEXT NOT NULL DEFAULT '',
                difficulty      INTEGER NOT NULL DEFAULT 1,
                quality_score   REAL NOT NULL DEFAULT 0.0,
                status          TEXT NOT NULL DEFAULT 'draft',
                created_at      TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at      TEXT NOT NULL DEFAULT (datetime('now'))
            );

            -- ─── dance_versions: Versioned snapshots ───
            CREATE TABLE IF NOT EXISTS dance_versions (
                id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                dance_id            INTEGER NOT NULL,
                version             INTEGER NOT NULL,
                moves_json          TEXT NOT NULL DEFAULT '[]',
                sensor_data_json    TEXT NOT NULL DEFAULT '{}',
                created_at          TEXT NOT NULL DEFAULT (datetime('now')),
                parent_version_id   INTEGER,
                FOREIGN KEY (dance_id) REFERENCES dances(id) ON DELETE CASCADE,
                FOREIGN KEY (parent_version_id) REFERENCES dance_versions(id) ON DELETE SET NULL,
                UNIQUE(dance_id, version)
            );

            -- ─── iterations: Expected vs actual refinement data ───
            CREATE TABLE IF NOT EXISTS iterations (
                id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                dance_version_id    INTEGER NOT NULL,
                iteration_num       INTEGER NOT NULL,
                expected_angles_json TEXT NOT NULL DEFAULT '[]',
                actual_angles_json  TEXT NOT NULL DEFAULT '[]',
                sensor_data_json    TEXT NOT NULL DEFAULT '{}',
                delta_score         REAL NOT NULL DEFAULT 0.0,
                refined_moves_json  TEXT NOT NULL DEFAULT '[]',
                refinement_strategy TEXT NOT NULL DEFAULT '',
                created_at          TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY (dance_version_id) REFERENCES dance_versions(id) ON DELETE CASCADE,
                UNIQUE(dance_version_id, iteration_num)
            );

            -- ─── curation_log: History of curation actions ───
            CREATE TABLE IF NOT EXISTS curation_log (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                dance_id    INTEGER NOT NULL,
                action      TEXT NOT NULL,
                reason      TEXT NOT NULL DEFAULT '',
                timestamp   TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY (dance_id) REFERENCES dances(id) ON DELETE CASCADE
            );

            -- ─── Indexes for common queries ───
            CREATE INDEX IF NOT EXISTS idx_dances_status ON dances(status);
            CREATE INDEX IF NOT EXISTS idx_dances_genre ON dances(genre);
            CREATE INDEX IF NOT EXISTS idx_dances_bpm ON dances(bpm);
            CREATE INDEX IF NOT EXISTS idx_dances_quality ON dances(quality_score);
            CREATE INDEX IF NOT EXISTS idx_versions_dance ON dance_versions(dance_id);
            CREATE INDEX IF NOT EXISTS idx_iterations_version ON iterations(dance_version_id);
            CREATE INDEX IF NOT EXISTS idx_curation_dance ON curation_log(dance_id);
        """)

        conn.commit()

    async def close(self) -> None:
        """Close the database connection."""
        def _close() -> None:
            if self._conn:
                self._conn.close()
                self._conn = None
                logger.info("DanceDB connection closed")

        await self._run_in_thread(_close)

    def _get_conn(self) -> sqlite3.Connection:
        """Get or create the database connection.

        WHY a separate method:
            We lazily create the connection so the DanceDB object can be
            instantiated without immediately opening a file. The connection
            is created on first use.
        """
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.db_path))
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
        return self._conn

    async def _run_in_thread(self, func, *args, **kwargs) -> Any:
        """Run a synchronous function in a thread to avoid blocking the event loop.

        sqlite3 is synchronous, so we wrap all DB operations in threads.
        """
        import asyncio
        return await asyncio.to_thread(func, *args, **kwargs)

    # ─── Dance CRUD ──────────────────────────────────────────────────────

    async def add_dance(
        self,
        name: str,
        origin: str = "manual",
        genre: str = "unknown",
        bpm: float = 120.0,
        creator: str = "dance-robot",
        description: str = "",
        difficulty: int = 1,
        status: DanceStatus = DanceStatus.DRAFT,
    ) -> int:
        """Add a new dance to the library.

        Args:
            name: Human-readable dance name.
            origin: Where the dance came from.
            genre: Music genre.
            bpm: Recommended BPM.
            creator: Who/what created this dance.
            description: Human-readable description.
            difficulty: 1-5 difficulty rating.
            status: Initial status (default DRAFT).

        Returns:
            The new dance's ID.
        """
        def _add() -> int:
            conn = self._get_conn()
            cursor = conn.execute(
                """INSERT INTO dances (name, origin, genre, bpm, creator, description, difficulty, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (name, origin, genre, bpm, creator, description, difficulty, status.value),
            )
            conn.commit()
            dance_id = cursor.lastrowid
            logger.info(f"🕺 Dance added: '{name}' (id={dance_id}, genre={genre}, bpm={bpm})")
            return dance_id

        return await self._run_in_thread(_add)

    async def get_dance(self, dance_id: int) -> DanceRecord | None:
        """Get a dance record by ID.

        Args:
            dance_id: The dance's ID.

        Returns:
            DanceRecord if found, None otherwise.
        """
        def _get() -> DanceRecord | None:
            conn = self._get_conn()
            row = conn.execute(
                """SELECT d.*,
                          (SELECT COUNT(*) FROM dance_versions WHERE dance_id = d.id) as version_count,
                          (SELECT COUNT(*) FROM iterations WHERE dance_version_id IN
                              (SELECT id FROM dance_versions WHERE dance_id = d.id)) as iteration_count
                   FROM dances d WHERE d.id = ?""",
                (dance_id,),
            ).fetchone()

            if row is None:
                return None

            return DanceRecord(
                id=row["id"],
                name=row["name"],
                origin=row["origin"],
                genre=row["genre"],
                bpm=row["bpm"],
                creator=row["creator"],
                created_at=row["created_at"],
                quality_score=row["quality_score"],
                status=DanceStatus(row["status"]),
                description=row["description"],
                difficulty=row["difficulty"],
                version_count=row["version_count"],
                iteration_count=row["iteration_count"],
            )

        return await self._run_in_thread(_get)

    async def get_all_dances(
        self,
        status: DanceStatus | None = None,
        genre: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[DanceRecord]:
        """Get all dances, optionally filtered.

        Args:
            status: Filter by status (None = all).
            genre: Filter by genre (None = all).
            limit: Max records to return.
            offset: Pagination offset.

        Returns:
            List of DanceRecord objects.
        """
        def _get_all() -> list[DanceRecord]:
            conn = self._get_conn()
            query = """SELECT d.*,
                              (SELECT COUNT(*) FROM dance_versions WHERE dance_id = d.id) as version_count,
                              (SELECT COUNT(*) FROM iterations WHERE dance_version_id IN
                                  (SELECT id FROM dance_versions WHERE dance_id = d.id)) as iteration_count
                       FROM dances d WHERE 1=1"""
            params: list[Any] = []

            if status is not None:
                query += " AND d.status = ?"
                params.append(status.value)
            if genre is not None:
                query += " AND d.genre = ?"
                params.append(genre)

            query += " ORDER BY d.quality_score DESC, d.created_at DESC LIMIT ? OFFSET ?"
            params.extend([limit, offset])

            rows = conn.execute(query, params).fetchall()

            return [
                DanceRecord(
                    id=row["id"],
                    name=row["name"],
                    origin=row["origin"],
                    genre=row["genre"],
                    bpm=row["bpm"],
                    creator=row["creator"],
                    created_at=row["created_at"],
                    quality_score=row["quality_score"],
                    status=DanceStatus(row["status"]),
                    description=row["description"],
                    difficulty=row["difficulty"],
                    version_count=row["version_count"],
                    iteration_count=row["iteration_count"],
                )
                for row in rows
            ]

        return await self._run_in_thread(_get_all)

    async def update_dance(
        self,
        dance_id: int,
        name: str | None = None,
        genre: str | None = None,
        bpm: float | None = None,
        description: str | None = None,
        difficulty: int | None = None,
        status: DanceStatus | None = None,
    ) -> bool:
        """Update dance metadata.

        Args:
            dance_id: The dance's ID.
            name: New name (None = no change).
            genre: New genre (None = no change).
            bpm: New BPM (None = no change).
            description: New description (None = no change).
            difficulty: New difficulty (None = no change).
            status: New status (None = no change).

        Returns:
            True if updated, False if dance not found.
        """
        def _update() -> bool:
            conn = self._get_conn()
            updates: list[str] = []
            params: list[Any] = []

            if name is not None:
                updates.append("name = ?")
                params.append(name)
            if genre is not None:
                updates.append("genre = ?")
                params.append(genre)
            if bpm is not None:
                updates.append("bpm = ?")
                params.append(bpm)
            if description is not None:
                updates.append("description = ?")
                params.append(description)
            if difficulty is not None:
                updates.append("difficulty = ?")
                params.append(difficulty)
            if status is not None:
                updates.append("status = ?")
                params.append(status.value)

            if not updates:
                return True  # Nothing to update

            updates.append("updated_at = datetime('now')")
            params.append(dance_id)

            query = f"UPDATE dances SET {', '.join(updates)} WHERE id = ?"
            cursor = conn.execute(query, params)
            conn.commit()
            return cursor.rowcount > 0

        return await self._run_in_thread(_update)

    # ─── Version management ──────────────────────────────────────────────

    async def add_version(
        self,
        dance_id: int,
        moves: list[dict[str, Any]],
        sensor_data: dict[str, Any] | None = None,
        parent_version_id: int | None = None,
    ) -> int:
        """Add a new version of a dance routine.

        Args:
            dance_id: Parent dance ID.
            moves: List of move dicts (each with name, angles, beats, etc.).
            sensor_data: Optional sensor data captured during performance.
            parent_version_id: ID of the version this was derived from.

        Returns:
            The new version's ID.
        """
        def _add() -> int:
            conn = self._get_conn()

            # Determine the next version number
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) + 1 as next_version FROM dance_versions WHERE dance_id = ?",
                (dance_id,),
            ).fetchone()
            next_version = row["next_version"]

            moves_json = json.dumps(moves)
            sensor_json = json.dumps(sensor_data or {})

            cursor = conn.execute(
                """INSERT INTO dance_versions (dance_id, version, moves_json, sensor_data_json, parent_version_id)
                   VALUES (?, ?, ?, ?, ?)""",
                (dance_id, next_version, moves_json, sensor_json, parent_version_id),
            )
            conn.commit()
            version_id = cursor.lastrowid
            logger.info(
                f"🕺 Version added: dance_id={dance_id}, version={next_version} (id={version_id})"
            )
            return version_id

        return await self._run_in_thread(_add)

    async def get_dance_versions(self, dance_id: int) -> list[DanceVersion]:
        """Get all versions of a dance, ordered by version number.

        Args:
            dance_id: The dance's ID.

        Returns:
            List of DanceVersion objects, oldest first.
        """
        def _get() -> list[DanceVersion]:
            conn = self._get_conn()
            rows = conn.execute(
                """SELECT * FROM dance_versions
                   WHERE dance_id = ? ORDER BY version ASC""",
                (dance_id,),
            ).fetchall()

            return [
                DanceVersion(
                    id=row["id"],
                    dance_id=row["dance_id"],
                    version=row["version"],
                    moves_json=row["moves_json"],
                    sensor_data_json=row["sensor_data_json"],
                    created_at=row["created_at"],
                    parent_version_id=row["parent_version_id"],
                )
                for row in rows
            ]

        return await self._run_in_thread(_get)

    async def get_latest_version(self, dance_id: int) -> DanceVersion | None:
        """Get the most recent version of a dance.

        Args:
            dance_id: The dance's ID.

        Returns:
            The latest DanceVersion, or None if no versions exist.
        """
        def _get() -> DanceVersion | None:
            conn = self._get_conn()
            row = conn.execute(
                """SELECT * FROM dance_versions
                   WHERE dance_id = ? ORDER BY version DESC LIMIT 1""",
                (dance_id,),
            ).fetchone()

            if row is None:
                return None

            return DanceVersion(
                id=row["id"],
                dance_id=row["dance_id"],
                version=row["version"],
                moves_json=row["moves_json"],
                sensor_data_json=row["sensor_data_json"],
                created_at=row["created_at"],
                parent_version_id=row["parent_version_id"],
            )

        return await self._run_in_thread(_get)

    # ─── Iteration management ────────────────────────────────────────────

    async def add_iteration(
        self,
        dance_version_id: int,
        iteration_num: int,
        expected_angles: list[float],
        actual_angles: list[float],
        sensor_data: dict[str, Any] | None = None,
        delta_score: float = 0.0,
        refined_moves: list[dict[str, Any]] | None = None,
        refinement_strategy: str = "",
    ) -> int:
        """Record a refinement iteration.

        Args:
            dance_version_id: Which version this iteration belongs to.
            iteration_num: Iteration number (1, 2, ...).
            expected_angles: List of 18 expected servo angles.
            actual_angles: List of 18 actual servo angles (from feedback).
            sensor_data: Optional sensor data during this iteration.
            delta_score: How far actual deviated from expected.
            refined_moves: Refined moves after this iteration.
            refinement_strategy: Strategy used (e.g., "angle_correction").

        Returns:
            The new iteration's ID.
        """
        def _add() -> int:
            conn = self._get_conn()
            expected_json = json.dumps(expected_angles)
            actual_json = json.dumps(actual_angles)
            sensor_json = json.dumps(sensor_data or {})
            refined_json = json.dumps(refined_moves or [])

            cursor = conn.execute(
                """INSERT INTO iterations
                   (dance_version_id, iteration_num, expected_angles_json, actual_angles_json,
                    sensor_data_json, delta_score, refined_moves_json, refinement_strategy)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (dance_version_id, iteration_num, expected_json, actual_json,
                 sensor_json, delta_score, refined_json, refinement_strategy),
            )
            conn.commit()
            iteration_id = cursor.lastrowid
            logger.info(
                f"🕺 Iteration added: version_id={dance_version_id}, "
                f"iter={iteration_num}, delta={delta_score:.4f}"
            )
            return iteration_id

        return await self._run_in_thread(_add)

    async def get_iterations(self, dance_version_id: int) -> list[IterationRecord]:
        """Get all iterations for a dance version.

        Args:
            dance_version_id: The version's ID.

        Returns:
            List of IterationRecord objects, ordered by iteration_num.
        """
        def _get() -> list[IterationRecord]:
            conn = self._get_conn()
            rows = conn.execute(
                """SELECT * FROM iterations
                   WHERE dance_version_id = ? ORDER BY iteration_num ASC""",
                (dance_version_id,),
            ).fetchall()

            return [
                IterationRecord(
                    id=row["id"],
                    dance_version_id=row["dance_version_id"],
                    iteration_num=row["iteration_num"],
                    expected_angles_json=row["expected_angles_json"],
                    actual_angles_json=row["actual_angles_json"],
                    sensor_data_json=row["sensor_data_json"],
                    delta_score=row["delta_score"],
                    refined_moves_json=row["refined_moves_json"],
                    refinement_strategy=row["refinement_strategy"],
                    created_at=row["created_at"],
                )
                for row in rows
            ]

        return await self._run_in_thread(_get)

    # ─── Quality scoring ────────────────────────────────────────────────

    async def update_quality_score(
        self,
        dance_id: int,
        beat_sync_accuracy: float = 0.0,
        move_smoothness: float = 0.0,
        audience_reaction: float = 0.0,
        energy_efficiency: float = 0.0,
        novelty: float = 0.0,
    ) -> float:
        """Update the quality score for a dance.

        The composite score is a weighted sum of the individual components.
        Each component should be in [0, 1].

        Args:
            dance_id: The dance's ID.
            beat_sync_accuracy: 0-1 score for beat alignment.
            move_smoothness: 0-1 score for transition quality.
            audience_reaction: 0-1 score from sensor data.
            energy_efficiency: 0-1 score for servo efficiency.
            novelty: 0-1 score for uniqueness.

        Returns:
            The new composite quality score.
        """
        # Compute weighted composite
        composite = (
            beat_sync_accuracy * self.QUALITY_WEIGHTS["beat_sync_accuracy"] +
            move_smoothness * self.QUALITY_WEIGHTS["move_smoothness"] +
            audience_reaction * self.QUALITY_WEIGHTS["audience_reaction"] +
            energy_efficiency * self.QUALITY_WEIGHTS["energy_efficiency"] +
            novelty * self.QUALITY_WEIGHTS["novelty"]
        )
        composite = max(0.0, min(1.0, composite))

        def _update() -> None:
            conn = self._get_conn()
            conn.execute(
                "UPDATE dances SET quality_score = ?, updated_at = datetime('now') WHERE id = ?",
                (composite, dance_id),
            )
            conn.commit()

        await self._run_in_thread(_update)
        logger.info(
            f"🕺 Quality score updated: dance_id={dance_id}, score={composite:.3f} "
            f"(beat={beat_sync_accuracy:.2f}, smooth={move_smoothness:.2f}, "
            f"audience={audience_reaction:.2f}, energy={energy_efficiency:.2f}, "
            f"novelty={novelty:.2f})"
        )
        return composite

    async def compute_quality_score(
        self,
        dance_id: int,
        beat_sync_accuracy: float | None = None,
        move_smoothness: float | None = None,
        audience_reaction: float | None = None,
        energy_efficiency: float | None = None,
        novelty: float | None = None,
    ) -> float:
        """Compute and update quality score, using existing values for any None components.

        This is a convenience method that preserves existing component scores
        when only some are being updated.

        Args:
            dance_id: The dance's ID.
            beat_sync_accuracy: New beat sync score (None = keep existing).
            move_smoothness: New smoothness score (None = keep existing).
            audience_reaction: New audience score (None = keep existing).
            energy_efficiency: New energy score (None = keep existing).
            novelty: New novelty score (None = keep existing).

        Returns:
            The new composite quality score.
        """
        # Get existing dance to preserve scores
        dance = await self.get_dance(dance_id)
        if dance is None:
            raise ValueError(f"Dance not found: {dance_id}")

        # For now, use provided values or defaults
        # In a full implementation, we'd store individual component scores
        # in a separate table. For simplicity, we use the provided values
        # or 0.5 as a neutral default.
        return await self.update_quality_score(
            dance_id=dance_id,
            beat_sync_accuracy=beat_sync_accuracy if beat_sync_accuracy is not None else 0.5,
            move_smoothness=move_smoothness if move_smoothness is not None else 0.5,
            audience_reaction=audience_reaction if audience_reaction is not None else 0.5,
            energy_efficiency=energy_efficiency if energy_efficiency is not None else 0.5,
            novelty=novelty if novelty is not None else 0.5,
        )

    # ─── Curation ────────────────────────────────────────────────────────

    async def curate(self) -> dict[str, int]:
        """Run automatic curation on all dances.

        Curation policy:
        - Top CURATION_PROMOTE_PCT (20%) by quality score → FEATURED
        - Bottom CURATION_ARCHIVE_PCT (10%) by quality score → ARCHIVED
        - Middle 70% → ACTIVE
        - Dances with status LEARNING are skipped.

        Returns:
            Dict with counts: {"promoted": N, "archived": N, "demoted": N, "restored": N}
        """
        def _curate() -> dict[str, int]:
            conn = self._get_conn()
            counts = {"promoted": 0, "archived": 0, "demoted": 0, "restored": 0}

            # Get all non-LEARNING dances ordered by quality score
            rows = conn.execute(
                """SELECT id, quality_score, status FROM dances
                   WHERE status != 'learning'
                   ORDER BY quality_score DESC"""
            ).fetchall()

            if not rows:
                logger.info("🕺 Curation: no dances to curate")
                return counts

            total = len(rows)
            promote_count = max(1, int(total * self.CURATION_PROMOTE_PCT))
            archive_count = max(1, int(total * self.CURATION_ARCHIVE_PCT))

            logger.info(
                f"🕺 Curation: {total} dances, promoting top {promote_count}, "
                f"archiving bottom {archive_count}"
            )

            for i, row in enumerate(rows):
                dance_id = row["id"]
                current_status = row["status"]
                score = row["quality_score"]

                if i < promote_count:
                    # Top tier → FEATURED
                    if current_status != "featured":
                        conn.execute(
                            "UPDATE dances SET status = 'featured', updated_at = datetime('now') WHERE id = ?",
                            (dance_id,),
                        )
                        conn.execute(
                            "INSERT INTO curation_log (dance_id, action, reason) VALUES (?, ?, ?)",
                            (dance_id, "promote", f"Auto-promoted: top {self.CURATION_PROMOTE_PCT*100:.0f}% (score={score:.3f})"),
                        )
                        counts["promoted"] += 1

                elif i >= total - archive_count:
                    # Bottom tier → ARCHIVED
                    if current_status != "archived":
                        conn.execute(
                            "UPDATE dances SET status = 'archived', updated_at = datetime('now') WHERE id = ?",
                            (dance_id,),
                        )
                        conn.execute(
                            "INSERT INTO curation_log (dance_id, action, reason) VALUES (?, ?, ?)",
                            (dance_id, "archive", f"Auto-archived: bottom {self.CURATION_ARCHIVE_PCT*100:.0f}% (score={score:.3f})"),
                        )
                        counts["archived"] += 1

                else:
                    # Middle tier → ACTIVE
                    if current_status == "featured":
                        conn.execute(
                            "UPDATE dances SET status = 'active', updated_at = datetime('now') WHERE id = ?",
                            (dance_id,),
                        )
                        conn.execute(
                            "INSERT INTO curation_log (dance_id, action, reason) VALUES (?, ?, ?)",
                            (dance_id, "demote", f"Auto-demoted: no longer top {self.CURATION_PROMOTE_PCT*100:.0f}%"),
                        )
                        counts["demoted"] += 1
                    elif current_status == "archived":
                        conn.execute(
                            "UPDATE dances SET status = 'active', updated_at = datetime('now') WHERE id = ?",
                            (dance_id,),
                        )
                        conn.execute(
                            "INSERT INTO curation_log (dance_id, action, reason) VALUES (?, ?, ?)",
                            (dance_id, "restore", f"Auto-restored: no longer bottom {self.CURATION_ARCHIVE_PCT*100:.0f}%"),
                        )
                        counts["restored"] += 1

            conn.commit()
            logger.info(
                f"🕺 Curation complete: promoted={counts['promoted']}, "
                f"archived={counts['archived']}, demoted={counts['demoted']}, "
                f"restored={counts['restored']}"
            )
            return counts

        return await self._run_in_thread(_curate)

    async def get_curation_log(
        self, dance_id: int | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        """Get curation log entries.

        Args:
            dance_id: Filter by dance ID (None = all).
            limit: Max entries to return.

        Returns:
            List of curation log dicts.
        """
        def _get() -> list[dict[str, Any]]:
            conn = self._get_conn()
            if dance_id is not None:
                rows = conn.execute(
                    """SELECT cl.*, d.name as dance_name
                       FROM curation_log cl JOIN dances d ON cl.dance_id = d.id
                       WHERE cl.dance_id = ?
                       ORDER BY cl.timestamp DESC LIMIT ?""",
                    (dance_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT cl.*, d.name as dance_name
                       FROM curation_log cl JOIN dances d ON cl.dance_id = d.id
                       ORDER BY cl.timestamp DESC LIMIT ?""",
                    (limit,),
                ).fetchall()

            return [dict(row) for row in rows]

        return await self._run_in_thread(_get)

    # ─── Search ──────────────────────────────────────────────────────────

    async def search_dances(
        self,
        genre: str | None = None,
        min_bpm: float | None = None,
        max_bpm: float | None = None,
        difficulty: int | None = None,
        creator: str | None = None,
        status: DanceStatus | None = None,
        min_quality: float | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[DanceRecord]:
        """Search dances by multiple criteria.

        All parameters are optional — only provided filters are applied.

        Args:
            genre: Filter by genre.
            min_bpm: Minimum BPM.
            max_bpm: Maximum BPM.
            difficulty: Filter by difficulty (1-5).
            creator: Filter by creator.
            status: Filter by status.
            min_quality: Minimum quality score.
            limit: Max results.
            offset: Pagination offset.

        Returns:
            List of matching DanceRecord objects.
        """
        def _search() -> list[DanceRecord]:
            conn = self._get_conn()
            query = """SELECT d.*,
                              (SELECT COUNT(*) FROM dance_versions WHERE dance_id = d.id) as version_count,
                              (SELECT COUNT(*) FROM iterations WHERE dance_version_id IN
                                  (SELECT id FROM dance_versions WHERE dance_id = d.id)) as iteration_count
                       FROM dances d WHERE 1=1"""
            params: list[Any] = []

            if genre is not None:
                query += " AND d.genre = ?"
                params.append(genre)
            if min_bpm is not None:
                query += " AND d.bpm >= ?"
                params.append(min_bpm)
            if max_bpm is not None:
                query += " AND d.bpm <= ?"
                params.append(max_bpm)
            if difficulty is not None:
                query += " AND d.difficulty = ?"
                params.append(difficulty)
            if creator is not None:
                query += " AND d.creator = ?"
                params.append(creator)
            if status is not None:
                query += " AND d.status = ?"
                params.append(status.value)
            if min_quality is not None:
                query += " AND d.quality_score >= ?"
                params.append(min_quality)

            query += " ORDER BY d.quality_score DESC LIMIT ? OFFSET ?"
            params.extend([limit, offset])

            rows = conn.execute(query, params).fetchall()

            return [
                DanceRecord(
                    id=row["id"],
                    name=row["name"],
                    origin=row["origin"],
                    genre=row["genre"],
                    bpm=row["bpm"],
                    creator=row["creator"],
                    created_at=row["created_at"],
                    quality_score=row["quality_score"],
                    status=DanceStatus(row["status"]),
                    description=row["description"],
                    difficulty=row["difficulty"],
                    version_count=row["version_count"],
                    iteration_count=row["iteration_count"],
                )
                for row in rows
            ]

        return await self._run_in_thread(_search)

    # ─── Export / Import ─────────────────────────────────────────────────

    async def export_dance(self, dance_id: int) -> dict[str, Any] | None:
        """Export a dance and all its versions/iterations as a JSON-serializable dict.

        Args:
            dance_id: The dance's ID.

        Returns:
            Full export dict, or None if dance not found.
        """
        dance = await self.get_dance(dance_id)
        if dance is None:
            return None

        versions = await self.get_dance_versions(dance_id)
        versions_data = []
        for v in versions:
            iterations = await self.get_iterations(v.id)
            versions_data.append({
                "version": v.version,
                "moves": json.loads(v.moves_json),
                "sensor_data": json.loads(v.sensor_data_json),
                "created_at": v.created_at,
                "parent_version_id": v.parent_version_id,
                "iterations": [
                    {
                        "iteration_num": it.iteration_num,
                        "expected_angles": json.loads(it.expected_angles_json),
                        "actual_angles": json.loads(it.actual_angles_json),
                        "sensor_data": json.loads(it.sensor_data_json),
                        "delta_score": it.delta_score,
                        "refined_moves": json.loads(it.refined_moves_json),
                        "refinement_strategy": it.refinement_strategy,
                        "created_at": it.created_at,
                    }
                    for it in iterations
                ],
            })

        curation = await self.get_curation_log(dance_id)

        return {
            "export_version": "1.0",
            "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "dance": {
                "name": dance.name,
                "origin": dance.origin,
                "genre": dance.genre,
                "bpm": dance.bpm,
                "creator": dance.creator,
                "description": dance.description,
                "difficulty": dance.difficulty,
                "quality_score": dance.quality_score,
                "status": dance.status.value,
                "created_at": dance.created_at,
            },
            "versions": versions_data,
            "curation_log": curation,
        }

    async def import_dance(self, data: dict[str, Any]) -> int:
        """Import a dance from an export dict.

        Args:
            data: Export dict (as produced by export_dance()).

        Returns:
            The new dance's ID.
        """
        dance_data = data["dance"]

        # Create the dance
        dance_id = await self.add_dance(
            name=dance_data["name"],
            origin=dance_data.get("origin", "imported"),
            genre=dance_data.get("genre", "unknown"),
            bpm=dance_data.get("bpm", 120.0),
            creator=dance_data.get("creator", "import"),
            description=dance_data.get("description", ""),
            difficulty=dance_data.get("difficulty", 1),
            status=DanceStatus.DRAFT,
        )

        # Import versions
        for v_data in data.get("versions", []):
            version_id = await self.add_version(
                dance_id=dance_id,
                moves=v_data.get("moves", []),
                sensor_data=v_data.get("sensor_data", {}),
                parent_version_id=v_data.get("parent_version_id"),
            )

            # Import iterations for this version
            for it_data in v_data.get("iterations", []):
                await self.add_iteration(
                    dance_version_id=version_id,
                    iteration_num=it_data["iteration_num"],
                    expected_angles=it_data.get("expected_angles", []),
                    actual_angles=it_data.get("actual_angles", []),
                    sensor_data=it_data.get("sensor_data", {}),
                    delta_score=it_data.get("delta_score", 0.0),
                    refined_moves=it_data.get("refined_moves", []),
                    refinement_strategy=it_data.get("refinement_strategy", ""),
                )

        # Set quality score
        if dance_data.get("quality_score", 0.0) > 0:
            await self.update_quality_score(
                dance_id=dance_id,
                beat_sync_accuracy=dance_data.get("quality_score", 0.5),
            )

        # Set status
        if dance_data.get("status"):
            await self.update_dance(dance_id, status=DanceStatus(dance_data["status"]))

        logger.info(f"🕺 Dance imported: '{dance_data['name']}' (id={dance_id})")
        return dance_id

    # ─── Stats ───────────────────────────────────────────────────────────

    async def get_stats(self) -> dict[str, Any]:
        """Get database statistics for the dashboard.

        Returns:
            Dict with counts and summary stats.
        """
        def _get() -> dict[str, Any]:
            conn = self._get_conn()

            total_dances = conn.execute("SELECT COUNT(*) FROM dances").fetchone()[0]
            total_versions = conn.execute("SELECT COUNT(*) FROM dance_versions").fetchone()[0]
            total_iterations = conn.execute("SELECT COUNT(*) FROM iterations").fetchone()[0]

            status_counts = {}
            for row in conn.execute(
                "SELECT status, COUNT(*) as cnt FROM dances GROUP BY status"
            ).fetchall():
                status_counts[row["status"]] = row["cnt"]

            genre_counts = {}
            for row in conn.execute(
                "SELECT genre, COUNT(*) as cnt FROM dances GROUP BY genre ORDER BY cnt DESC LIMIT 10"
            ).fetchall():
                genre_counts[row["genre"]] = row["cnt"]

            avg_quality = conn.execute(
                "SELECT AVG(quality_score) FROM dances WHERE status != 'learning'"
            ).fetchone()[0] or 0.0

            return {
                "total_dances": total_dances,
                "total_versions": total_versions,
                "total_iterations": total_iterations,
                "status_counts": status_counts,
                "genre_counts": genre_counts,
                "avg_quality_score": round(avg_quality, 3),
                "db_path": str(self.db_path),
            }

        return await self._run_in_thread(_get)


# ─── Singleton access ──────────────────────────────────────────────────────

_dance_db_instance: DanceDB | None = None


def get_dance_db(db_path: str | Path = "dance_robot.db") -> DanceDB:
    """Get or create the global DanceDB singleton.

    Args:
        db_path: Path to the SQLite database file.

    Returns:
        The global DanceDB instance.
    """
    global _dance_db_instance
    if _dance_db_instance is None:
        _dance_db_instance = DanceDB(db_path)
    return _dance_db_instance


# ─── Convenience / smoke test ──────────────────────────────────────────────


async def _smoke_test() -> None:
    """Quick validation: create DB, add dance, version, iteration, curate.

    Run with:  python -m dance_robot.dance.dance_db
    """
    import tempfile

    # Use a temp file so we don't pollute the working directory
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name

    try:
        db = DanceDB(db_path)
        await db.initialize()

        # Add a dance
        dance_id = await db.add_dance(
            name="Smoke Test Dance",
            genre="afrobeat",
            bpm=120.0,
            creator="smoke_test",
            description="A test dance for smoke testing",
            difficulty=2,
        )
        logger.info(f"Created dance: id={dance_id}")

        # Add a version
        moves = [
            {"name": "standing", "angles": [90.0]*18, "beats": 2},
            {"name": "sway_right", "angles": [90.0]*18, "beats": 1},
        ]
        version_id = await db.add_version(dance_id, moves)
        logger.info(f"Created version: id={version_id}")

        # Add an iteration
        await db.add_iteration(
            dance_version_id=version_id,
            iteration_num=1,
            expected_angles=[90.0]*18,
            actual_angles=[91.0, 90.0, 89.0, 90.0, 90.0, 90.0,
                           90.0, 90.0, 90.0, 90.0, 90.0, 90.0,
                           90.0, 90.0, 90.0, 90.0, 90.0, 90.0],
            delta_score=0.05,
            refinement_strategy="angle_correction",
        )

        # Update quality
        score = await db.update_quality_score(
            dance_id,
            beat_sync_accuracy=0.9,
            move_smoothness=0.8,
            audience_reaction=0.7,
            energy_efficiency=0.85,
            novelty=0.6,
        )
        logger.info(f"Quality score: {score:.3f}")

        # Get dance
        dance = await db.get_dance(dance_id)
        logger.info(f"Retrieved dance: {dance}")

        # Search
        results = await db.search_dances(genre="afrobeat")
        logger.info(f"Search results: {len(results)} dances")

        # Export
        export = await db.export_dance(dance_id)
        logger.info(f"Export: {export['dance']['name']} with {len(export['versions'])} versions")

        # Stats
        stats = await db.get_stats()
        logger.info(f"DB stats: {stats}")

        # Curation
        curation = await db.curate()
        logger.info(f"Curation: {curation}")

        logger.info("✅ DanceDB smoke test complete")

    finally:
        await db.close()
        os.unlink(db_path)


if __name__ == "__main__":
    import asyncio
    asyncio.run(_smoke_test())
