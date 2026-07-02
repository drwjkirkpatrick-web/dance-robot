# test_dance_db.py — Dance database tests
#
# Tests SQLite dance database: CRUD, versioning, iterations,
# quality scoring, curation, search, export/import.
# All methods are async — tests use pytest-asyncio.
# DanceDB returns dataclass objects (DanceRecord, DanceVersion), not dicts.
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import json

import pytest
from dance_robot.dance.dance_db import DanceDB, DanceStatus


@pytest.fixture
async def db(tmp_path):
    """Fresh initialized DanceDB for each test."""
    db_path = tmp_path / "test_dance.db"
    database = DanceDB(db_path=str(db_path))
    await database.initialize()
    yield database
    await database.close()


@pytest.fixture
def sample_moves():
    """Sample moves as list of dicts."""
    return [
        {"name": "standing", "angles": [90.0] * 18, "beats": 2},
        {"name": "sway_right", "angles": [90.0] * 18, "beats": 2},
    ]


class TestDanceCRUD:
    """Create, read, update, delete dances."""

    @pytest.mark.asyncio
    async def test_add_dance(self, db):
        dance_id = await db.add_dance(
            name="Test Azonto",
            origin="Ghana",
            genre="Azonto",
            bpm=120.0,
            creator="test",
        )
        assert dance_id > 0

    @pytest.mark.asyncio
    async def test_get_dance(self, db):
        dance_id = await db.add_dance(
            name="Test Dance",
            origin="Test",
            genre="Test",
            bpm=100.0,
            creator="test",
        )
        dance = await db.get_dance(dance_id)
        assert dance is not None
        assert dance.name == "Test Dance"
        assert dance.bpm == 100.0

    @pytest.mark.asyncio
    async def test_get_nonexistent_dance(self, db):
        dance = await db.get_dance(99999)
        assert dance is None

    @pytest.mark.asyncio
    async def test_get_all_dances(self, db):
        await db.add_dance("Dance A", origin="A", genre="A", bpm=100, creator="test")
        await db.add_dance("Dance B", origin="B", genre="B", bpm=120, creator="test")
        dances = await db.get_all_dances()
        assert len(dances) >= 2

    @pytest.mark.asyncio
    async def test_update_quality_score(self, db):
        dance_id = await db.add_dance("Test", origin="T", genre="T", bpm=100, creator="test")
        # update_quality_score takes individual 0-1 component scores
        composite = await db.update_quality_score(
            dance_id,
            beat_sync_accuracy=0.9,
            move_smoothness=0.8,
            audience_reaction=0.7,
            energy_efficiency=0.6,
            novelty=0.5,
        )
        # Weighted composite: 0.9*0.30 + 0.8*0.25 + 0.7*0.20 + 0.6*0.15 + 0.5*0.10
        expected = 0.9*0.30 + 0.8*0.25 + 0.7*0.20 + 0.6*0.15 + 0.5*0.10
        assert composite == pytest.approx(expected)
        dance = await db.get_dance(dance_id)
        assert dance.quality_score == pytest.approx(expected)


class TestVersioning:
    """Dance version management."""

    @pytest.mark.asyncio
    async def test_add_version(self, db, sample_moves):
        dance_id = await db.add_dance("Test", origin="T", genre="T", bpm=100, creator="test")
        version_id = await db.add_version(
            dance_id=dance_id,
            moves=sample_moves,
            sensor_data={},
        )
        assert version_id > 0

    @pytest.mark.asyncio
    async def test_get_dance_versions(self, db, sample_moves):
        dance_id = await db.add_dance("Test", origin="T", genre="T", bpm=100, creator="test")
        await db.add_version(dance_id, sample_moves, {})
        await db.add_version(dance_id, sample_moves, {})
        versions = await db.get_dance_versions(dance_id)
        assert len(versions) == 2

    @pytest.mark.asyncio
    async def test_version_parent_tracking(self, db, sample_moves):
        dance_id = await db.add_dance("Test", origin="T", genre="T", bpm=100, creator="test")
        v1 = await db.add_version(dance_id, sample_moves, {})
        v2 = await db.add_version(dance_id, sample_moves, {}, parent_version_id=v1)
        versions = await db.get_dance_versions(dance_id)
        v2_data = [v for v in versions if v.id == v2][0]
        assert v2_data.parent_version_id == v1


class TestIterations:
    """Iteration tracking."""

    @pytest.mark.asyncio
    async def test_add_iteration(self, db, sample_moves):
        dance_id = await db.add_dance("Test", origin="T", genre="T", bpm=100, creator="test")
        version_id = await db.add_version(dance_id, sample_moves, {})
        iter_id = await db.add_iteration(
            dance_version_id=version_id,
            iteration_num=1,
            expected_angles=[90.0] * 18,
            actual_angles=[91.0] * 18,
            sensor_data={},
            delta_score=0.05,
            refined_moves=sample_moves,
            refinement_strategy="angle_correction",
        )
        assert iter_id > 0

    @pytest.mark.asyncio
    async def test_get_iterations(self, db, sample_moves):
        dance_id = await db.add_dance("Test", origin="T", genre="T", bpm=100, creator="test")
        version_id = await db.add_version(dance_id, sample_moves, {})
        await db.add_iteration(version_id, 1, [90.0]*18, [91.0]*18, {}, 0.1, sample_moves, "test")
        await db.add_iteration(version_id, 2, [90.0]*18, [90.5]*18, {}, 0.05, sample_moves, "test")
        iterations = await db.get_iterations(version_id)
        assert len(iterations) == 2


class TestCuration:
    """Auto-curation: promote top, archive bottom."""

    @pytest.mark.asyncio
    async def test_curate_promotes_top(self, db):
        for i in range(10):
            dance_id = await db.add_dance(f"Dance {i}", origin="T", genre="T", bpm=100, creator="test")
            await db.update_quality_score(dance_id, float(i * 10))

        await db.curate()
        dances = await db.get_all_dances()
        promoted = [d for d in dances if d.status == DanceStatus.FEATURED]
        assert len(promoted) >= 1

    @pytest.mark.asyncio
    async def test_curate_archives_bottom(self, db):
        for i in range(10):
            dance_id = await db.add_dance(f"Dance {i}", origin="T", genre="T", bpm=100, creator="test")
            await db.update_quality_score(dance_id, float(i * 10))

        await db.curate()
        dances = await db.get_all_dances()
        archived = [d for d in dances if d.status == DanceStatus.ARCHIVED]
        assert len(archived) >= 1


class TestSearch:
    """Search functionality."""

    @pytest.mark.asyncio
    async def test_search_by_genre(self, db):
        await db.add_dance("Azonto 1", origin="Ghana", genre="Azonto", bpm=120, creator="test")
        await db.add_dance("Soukous 1", origin="Congo", genre="Soukous", bpm=130, creator="test")
        results = await db.search_dances(genre="Azonto")
        assert len(results) >= 1
        assert results[0].genre == "Azonto"

    @pytest.mark.asyncio
    async def test_search_by_bpm_range(self, db):
        await db.add_dance("Slow", origin="T", genre="T", bpm=80, creator="test")
        await db.add_dance("Fast", origin="T", genre="T", bpm=160, creator="test")
        results = await db.search_dances(min_bpm=100, max_bpm=200)
        assert len(results) >= 1
        assert results[0].bpm >= 100

    @pytest.mark.asyncio
    async def test_search_by_creator(self, db):
        await db.add_dance("A", origin="T", genre="T", bpm=100, creator="alice")
        await db.add_dance("B", origin="T", genre="T", bpm=100, creator="bob")
        results = await db.search_dances(creator="alice")
        assert len(results) == 1
        assert results[0].creator == "alice"


class TestExportImport:
    """JSON export/import."""

    @pytest.mark.asyncio
    async def test_export_dance(self, db, sample_moves):
        dance_id = await db.add_dance("Export Test", origin="T", genre="T", bpm=100, creator="test")
        await db.add_version(dance_id, sample_moves, {})
        exported = await db.export_dance(dance_id)
        assert exported["dance"]["name"] == "Export Test"
        assert "versions" in exported
        assert len(exported["versions"]) == 1

    @pytest.mark.asyncio
    async def test_import_dance(self, db, sample_moves):
        export_data = {
            "export_version": "1.0",
            "dance": {
                "name": "Imported Dance",
                "origin": "Import",
                "genre": "Test",
                "bpm": 110.0,
                "creator": "importer",
                "description": "",
                "difficulty": 1,
                "quality_score": 0.0,
                "status": "draft",
                "created_at": "",
            },
            "versions": [
                {"version": 1, "moves": sample_moves, "sensor_data": {}, "parent_version_id": None},
            ],
        }
        dance_id = await db.import_dance(export_data)
        assert dance_id > 0
        dance = await db.get_dance(dance_id)
        assert dance.name == "Imported Dance"
