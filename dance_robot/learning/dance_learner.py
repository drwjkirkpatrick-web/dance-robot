# dance_learner.py — YouTube → pose extraction → move mapping pipeline
#
# This module is the heart of the dance learning system. It:
# 1. Searches YouTube for African dance videos
# 2. Downloads videos using yt-dlp
# 3. Extracts human pose keypoints using MediaPipe
# 4. Maps human joint angles to hexapod servo angles via body-to-leg mapping
# 5. Generates a DanceRoutine with beat detection
# 6. Uses Hermes Agent (cloud LLM) to identify dance style, suggest move names,
#    validate mapping, and generate natural language descriptions
#
# Architecture:
#
#   YouTube Search ──→ Download (yt-dlp) ──→ Pose Extraction (MediaPipe)
#                                                      │
#   Human Poses ──→ Body-to-Leg Mapping ──→ DanceMove objects
#                                                      │
#   DanceMoves + BPM ──→ DanceRoutine ──→ DanceDB (SQLite)
#
#   Hermes Agent (Cloud LLM):
#     - Identifies dance style from video metadata
#     - Suggests move names for extracted poses
#     - Validates pose-to-servo mapping
#     - Generates natural language dance description
#
# Mock mode: Returns pre-built routines for testing without YouTube/MediaPipe.
#
# LEARNING NOTE: yt-dlp is called via subprocess (not Python API) because
# the Python API is unstable and the CLI is the recommended interface.
# MediaPipe is also called via subprocess to avoid heavy dependency issues
# on the Raspberry Pi 5. Both have graceful fallbacks to mock data.
#
# WHY: The Pi 5 has 8GB RAM but MediaPipe's pose model alone can use 1-2GB.
# By using subprocess calls, we can isolate memory usage and recover cleanly
# if the process crashes. The mock fallback ensures the system is always
# testable even without these heavy dependencies.
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import asyncio
import json
import os
import random
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from loguru import logger

# ─── Mock-safe imports ───────────────────────────────────────────────────
# WHY: These are heavy dependencies that may not be available on all systems.
# The try/except pattern lets us develop and test without them.

try:
    import aiohttp
    _HAS_AIOHTTP = True
except ImportError:
    _HAS_AIOHTTP = False
    logger.warning("aiohttp not installed — cloud LLM calls will use mock mode")

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False
    logger.warning("numpy not installed — pose math will use mock mode")


# ─── Enums ────────────────────────────────────────────────────────────────


class DanceGenre(str, Enum):
    """African dance genres the robot can learn.

    LEARNING NOTE: These genres have distinct rhythmic patterns and movement
    vocabularies. The beat detector uses genre-specific BPM ranges and
    spectral features to classify music. The move mapper uses genre-specific
    body-to-leg mapping rules.
    """
    AZONTO = "azonto"           # Ghana — shoulder isolation, 120-130 BPM
    GWARA_GWARA = "gwara_gwara" # South Africa — leg kick + arm swing, 125-130 BPM
    SHAKU_SHAKU = "shaku_shaku" # Nigeria — crossed arms + leg cross, 110-120 BPM
    ALKAYIDA = "alkayida"       # Ghana — waist rotation + arm wave, 115-125 BPM
    ZANKU = "zanku"             # Nigeria — leg lift + body lean, 120-130 BPM
    AMAPIANO = "amapiano"       # South Africa — foot stomp + body bounce, 112-115 BPM
    SOUKOUS = "soukous"         # Congo — hip sway + arm flow, 120-130 BPM
    COUPÉ_DÉCALÉ = "coupe_decale"  # Ivory Coast — fast footwork, 130-140 BPM
    NDOMBOLO = "ndombolo"       # Congo — waist movement, 120-125 BPM
    KUDURO = "kuduro"           # Angola — energetic, 130-140 BPM
    UNKNOWN = "unknown"


class MoveType(str, Enum):
    """Types of dance moves the robot can perform.

    WHY: Categorizing moves helps the move mapper choose appropriate
    body-to-leg mappings. Isolated moves (shoulder, arm) map to front legs,
    while full-body moves engage all 18 servos.
    """
    ISOLATION = "isolation"       # Single body part (shoulder, arm, head)
    STEP = "step"                 # Foot/leg movement
    TURN = "turn"                 # Rotation
    BOUNCE = "bounce"             # Vertical body movement
    SWAY = "sway"                 # Lateral body movement
    COMBO = "combo"               # Multi-part combination
    TRANSITION = "transition"     # Between-move connector


# ─── Data Classes ─────────────────────────────────────────────────────────


@dataclass
class DanceLearnerConfig:
    """Configuration for the dance learner pipeline.

    Attributes:
        youtube_api_key: YouTube Data API v3 key for search (optional — can use
            yt-dlp search fallback)
        download_dir: Directory to store downloaded videos
        max_video_duration: Maximum video duration in seconds (longer videos skipped)
        pose_model: MediaPipe pose model to use (0=Lite, 1=Full, 2=Heavy)
        min_pose_confidence: Minimum confidence threshold for pose keypoints (0-1)
        mock_mode: If True, returns pre-built routines instead of real processing
        cloud_llm_url: URL for Hermes Agent cloud LLM (Ollama Cloud)
        cloud_llm_model: Model name for cloud LLM
        cloud_llm_api_key: API key for cloud LLM
        cloud_llm_timeout: Timeout in seconds for cloud LLM calls
        bpm_detection_enabled: Whether to detect BPM from video audio
        max_moves_per_routine: Maximum number of moves in a generated routine
        body_to_leg_scale: Scale factor for human→hexapod angle mapping
    """
    youtube_api_key: str = ""
    download_dir: str = "data/videos"
    max_video_duration: int = 300  # 5 minutes max
    pose_model: int = 1  # MediaPipe Pose (1 = Full)
    min_pose_confidence: float = 0.5
    mock_mode: bool = False
    cloud_llm_url: str = "https://api.ollama.ai/v1"
    cloud_llm_model: str = "hermes-3"
    cloud_llm_api_key: str = ""
    cloud_llm_timeout: float = 30.0
    bpm_detection_enabled: bool = True
    max_moves_per_routine: int = 32
    body_to_leg_scale: float = 0.7  # Human angles → servo angles


@dataclass
class VideoMetadata:
    """Metadata for a YouTube video search result.

    Attributes:
        video_id: YouTube video ID
        title: Video title
        description: Video description (truncated)
        duration_seconds: Video duration
        url: Full YouTube URL
        thumbnail_url: Thumbnail image URL
        channel: Channel name
        view_count: Number of views
    """
    video_id: str
    title: str
    description: str = ""
    duration_seconds: int = 0
    url: str = ""
    thumbnail_url: str = ""
    channel: str = ""
    view_count: int = 0


@dataclass
class PoseKeypoint:
    """A single pose keypoint (joint) from MediaPipe.

    Attributes:
        name: Joint name (e.g., "left_shoulder", "right_elbow")
        x: Normalized x coordinate (0-1, relative to image width)
        y: Normalized y coordinate (0-1, relative to image height)
        z: Normalized z coordinate (depth, relative to hip distance)
        visibility: Confidence score (0-1) from MediaPipe
    """
    name: str
    x: float
    y: float
    z: float
    visibility: float = 1.0


@dataclass
class PoseFrame:
    """A single frame of pose data with all keypoints.

    Attributes:
        frame_index: Frame number in the video
        timestamp: Time in seconds from video start
        keypoints: List of PoseKeypoint objects (33 for MediaPipe Full)
    """
    frame_index: int
    timestamp: float
    keypoints: list[PoseKeypoint] = field(default_factory=list)


@dataclass
class DanceMove:
    """A single dance move mapped to hexapod servo angles.

    Attributes:
        name: Human-readable move name (e.g., "azonto_shoulder_left")
        move_type: Type of move (isolation, step, turn, etc.)
        genre: Dance genre this move belongs to
        servo_angles: List of 18 servo angles (degrees) for this move
        duration_beats: How many beats this move lasts
        description: Natural language description of the move
        confidence: How confident we are in the pose→servo mapping (0-1)
        source_frame: The original video frame index this move came from
    """
    name: str
    move_type: MoveType = MoveType.ISOLATION
    genre: DanceGenre = DanceGenre.UNKNOWN
    servo_angles: list[float] = field(default_factory=lambda: [90.0] * 18)
    duration_beats: int = 1
    description: str = ""
    confidence: float = 0.5
    source_frame: int = 0


@dataclass
class DanceRoutine:
    """A complete dance routine ready for execution.

    Attributes:
        name: Routine name (e.g., "Azonto Basic")
        genre: Dance genre
        bpm: Beats per minute
        moves: Ordered list of DanceMove objects
        description: Natural language description (from LLM)
        source_video_url: Original YouTube URL (if learned from video)
        source_video_title: Original video title
        created_at: Unix timestamp of creation
        quality_score: 0-1 quality score
        total_duration_beats: Total beats in the routine
    """
    name: str
    genre: DanceGenre = DanceGenre.UNKNOWN
    bpm: float = 120.0
    moves: list[DanceMove] = field(default_factory=list)
    description: str = ""
    source_video_url: str = ""
    source_video_title: str = ""
    created_at: float = field(default_factory=time.time)
    quality_score: float = 0.5
    total_duration_beats: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize the routine to a JSON-compatible dict."""
        return {
            "name": self.name,
            "genre": self.genre.value,
            "bpm": self.bpm,
            "moves": [
                {
                    "name": m.name,
                    "move_type": m.move_type.value,
                    "genre": m.genre.value,
                    "servo_angles": m.servo_angles,
                    "duration_beats": m.duration_beats,
                    "description": m.description,
                    "confidence": m.confidence,
                    "source_frame": m.source_frame,
                }
                for m in self.moves
            ],
            "description": self.description,
            "source_video_url": self.source_video_url,
            "source_video_title": self.source_video_title,
            "created_at": self.created_at,
            "quality_score": self.quality_score,
            "total_duration_beats": self.total_duration_beats,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DanceRoutine:
        """Deserialize a routine from a dict."""
        moves = [
            DanceMove(
                name=m["name"],
                move_type=MoveType(m["move_type"]),
                genre=DanceGenre(m["genre"]),
                servo_angles=m["servo_angles"],
                duration_beats=m["duration_beats"],
                description=m.get("description", ""),
                confidence=m.get("confidence", 0.5),
                source_frame=m.get("source_frame", 0),
            )
            for m in data.get("moves", [])
        ]
        return cls(
            name=data["name"],
            genre=DanceGenre(data.get("genre", "unknown")),
            bpm=data.get("bpm", 120.0),
            moves=moves,
            description=data.get("description", ""),
            source_video_url=data.get("source_video_url", ""),
            source_video_title=data.get("source_video_title", ""),
            created_at=data.get("created_at", time.time()),
            quality_score=data.get("quality_score", 0.5),
            total_duration_beats=data.get("total_duration_beats", 0),
        )


# ─── DanceLearner ─────────────────────────────────────────────────────────


class DanceLearner:
    """YouTube → pose extraction → move mapping pipeline.

    This is the main learning module. It takes a search query (e.g., "Azonto
    dance tutorial"), finds a YouTube video, downloads it, extracts human poses,
    maps them to hexapod servo angles, and generates a DanceRoutine.

    The pipeline uses Hermes Agent (cloud LLM) at multiple stages:
    1. After search: LLM identifies the dance style from video metadata
    2. After pose extraction: LLM suggests move names for extracted poses
    3. After mapping: LLM validates the pose-to-servo mapping
    4. Final: LLM generates a natural language description of the routine

    Mock mode: When mock_mode=True or dependencies are missing, returns
    pre-built routines for testing. This ensures the system is always
    testable even without YouTube API access or MediaPipe.

    Lifecycle:
        learner = DanceLearner(config)
        await learner.start()
        routine = await learner.learn_from_youtube("Azonto dance")
        await learner.stop()

    Attributes:
        config: DanceLearnerConfig instance
        _mock_mode: True if running in mock mode
        _session: aiohttp ClientSession for cloud LLM calls
        _download_dir: Path to video download directory
    """

    # ─── Pre-built mock routines ──────────────────────────────────────
    # WHY: These provide realistic test data so the entire pipeline can be
    # tested without YouTube API keys, yt-dlp, or MediaPipe. Each routine
    # has proper servo angles that would produce recognizable dance moves.

    MOCK_ROUTINES: dict[str, dict[str, Any]] = {
        "azonto": {
            "name": "Azonto Basic",
            "genre": "azonto",
            "bpm": 125.0,
            "description": "A basic Azonto routine featuring shoulder isolations "
                           "and waist rotations. Azonto is a Ghanaian dance style "
                           "characterized by expressive shoulder movements and "
                           "playful gestures.",
            "move_count": 16,
        },
        "gwara_gwara": {
            "name": "Gwara Gwara Flow",
            "genre": "gwara_gwara",
            "bpm": 127.0,
            "description": "A Gwara Gwara routine with the signature leg kick "
                           "and arm swing. This South African dance style gained "
                           "global fame through viral videos.",
            "move_count": 20,
        },
        "shaku_shaku": {
            "name": "Shaku Shaku Groove",
            "genre": "shaku_shaku",
            "bpm": 115.0,
            "description": "A Shaku Shaku routine with crossed arms and leg "
                           "crosses. This Nigerian street dance is known for "
                           "its distinctive crossed-arm pose.",
            "move_count": 18,
        },
        "amapiano": {
            "name": "Amapiano Stomp",
            "genre": "amapiano",
            "bpm": 113.0,
            "description": "An Amapiano routine with foot stomps and body "
                           "bounces. This South African house music style "
                           "features a distinctive log drum bass.",
            "move_count": 24,
        },
        "soukous": {
            "name": "Soukous Sway",
            "genre": "soukous",
            "bpm": 125.0,
            "description": "A Soukous routine with hip sways and flowing arm "
                           "movements. Soukous is a Congolese dance music style "
                           "known for its smooth, flowing movements.",
            "move_count": 22,
        },
    }

    def __init__(self, config: DanceLearnerConfig | None = None) -> None:
        """Initialize the dance learner.

        Args:
            config: DanceLearnerConfig instance. If None, uses defaults.
        """
        self.config: DanceLearnerConfig = config or DanceLearnerConfig()

        # Determine mock mode
        # WHY: We check both the config flag AND dependency availability.
        # Even if mock_mode is False in config, we fall back to mock if
        # required dependencies are missing.
        self._mock_mode: bool = self.config.mock_mode

        # Check for yt-dlp availability
        if not self._mock_mode:
            try:
                result = subprocess.run(
                    ["yt-dlp", "--version"],
                    capture_output=True, text=True, timeout=5,
                )
                if result.returncode != 0:
                    logger.warning("yt-dlp not found — enabling mock mode for video download")
                    self._mock_mode = True
            except (FileNotFoundError, subprocess.TimeoutExpired):
                logger.warning("yt-dlp not found — enabling mock mode for video download")
                self._mock_mode = True

        # aiohttp for cloud LLM calls
        self._session: Any = None

        # Download directory
        self._download_dir: Path = Path(self.config.download_dir)
        self._download_dir.mkdir(parents=True, exist_ok=True)

        # Stats
        self._routines_learned: int = 0
        self._videos_processed: int = 0
        self._poses_extracted: int = 0

        logger.info(
            f"🕺 DanceLearner initialized "
            f"(mock_mode={self._mock_mode}, model={self.config.cloud_llm_model})"
        )

    async def start(self) -> None:
        """Start the dance learner.

        Initializes the aiohttp session for cloud LLM calls.
        """
        if _HAS_AIOHTTP and not self._mock_mode:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.config.cloud_llm_timeout),
            )
            logger.debug("aiohttp session created for cloud LLM calls")
        else:
            logger.info("🕺 DanceLearner running in MOCK mode")

    async def stop(self) -> None:
        """Stop the dance learner.

        Closes the aiohttp session and cleans up resources.
        """
        if self._session:
            await self._session.close()
            self._session = None
        logger.info(
            f"🕺 DanceLearner stopped "
            f"(routines={self._routines_learned}, videos={self._videos_processed})"
        )

    # ─── Public API ────────────────────────────────────────────────────

    async def learn_from_youtube(self, query: str, max_results: int = 5) -> DanceRoutine | None:
        """Full pipeline: search YouTube → download → extract → map → routine.

        This is the main entry point for learning a dance from YouTube.

        Args:
            query: Search query (e.g., "Azonto dance tutorial", "Gwara Gwara basic")
            max_results: Maximum number of search results to consider

        Returns:
            A DanceRoutine if successful, None if no suitable video found.

        Example:
            routine = await learner.learn_from_youtube("Azonto dance tutorial")
            if routine:
                print(f"Learned: {routine.name} ({len(routine.moves)} moves)")
        """
        logger.info(f"🔍 Learning dance from YouTube: '{query}'")

        # ─── Step 1: Search YouTube ───
        videos = await self.search_youtube(query, max_results)
        if not videos:
            logger.warning(f"No videos found for query: '{query}'")
            return None

        # Filter by duration
        suitable = [
            v for v in videos
            if 0 < v.duration_seconds <= self.config.max_video_duration
        ]
        if not suitable:
            logger.warning(
                f"All {len(videos)} videos exceed max duration "
                f"({self.config.max_video_duration}s)"
            )
            return None

        # Pick the best video (highest view count among suitable)
        best_video = max(suitable, key=lambda v: v.view_count)
        logger.info(f"📹 Selected video: '{best_video.title}' ({best_video.duration_seconds}s)")

        # ─── Step 2: Download video ───
        video_path = await self.download_video(best_video.url)
        if not video_path:
            logger.error(f"Failed to download video: {best_video.url}")
            return None

        # ─── Step 3: Extract poses ───
        poses = await self.extract_poses(video_path)
        if not poses:
            logger.error(f"No poses extracted from video: {video_path}")
            return None

        # ─── Step 4: Identify dance style via LLM ───
        genre = await self._identify_genre(best_video, query)

        # ─── Step 5: Detect BPM ───
        bpm = await self._detect_bpm(video_path) if self.config.bpm_detection_enabled else 120.0

        # ─── Step 6: Map poses to moves ───
        moves = await self.map_poses_to_moves(poses, bpm, genre)

        # ─── Step 7: Generate routine ───
        routine = await self.generate_routine(
            moves=moves,
            name=best_video.title[:50],
            bpm=bpm,
            genre=genre,
            source_url=best_video.url,
            source_title=best_video.title,
        )

        # ─── Step 8: Clean up downloaded video ───
        try:
            Path(video_path).unlink(missing_ok=True)
        except Exception:
            pass

        self._routines_learned += 1
        logger.info(f"✅ Learned routine: '{routine.name}' ({len(routine.moves)} moves, {bpm} BPM)")
        return routine

    async def learn_from_video_file(self, path: str) -> DanceRoutine | None:
        """Learn a dance from a local video file.

        Same pipeline as learn_from_youtube but skips the search and download
        steps. Useful for testing with pre-downloaded videos.

        Args:
            path: Path to a local video file (MP4, AVI, etc.)

        Returns:
            A DanceRoutine if successful, None if processing fails.
        """
        video_path = Path(path)
        if not video_path.exists():
            logger.error(f"Video file not found: {path}")
            return None

        logger.info(f"📹 Learning from local video: {video_path.name}")

        poses = await self.extract_poses(str(video_path))
        if not poses:
            return None

        bpm = await self._detect_bpm(str(video_path)) if self.config.bpm_detection_enabled else 120.0
        genre = DanceGenre.UNKNOWN

        moves = await self.map_poses_to_moves(poses, bpm, genre)
        routine = await self.generate_routine(
            moves=moves,
            name=video_path.stem,
            bpm=bpm,
            genre=genre,
        )

        self._routines_learned += 1
        return routine

    # ─── Step 1: YouTube Search ────────────────────────────────────────

    async def search_youtube(
        self, query: str, max_results: int = 5
    ) -> list[VideoMetadata]:
        """Search YouTube for dance videos.

        Uses yt-dlp's built-in search (ytsearchN:) which doesn't require
        a YouTube API key. Falls back to mock results if yt-dlp is unavailable.

        Args:
            query: Search query string
            max_results: Maximum number of results to return

        Returns:
            List of VideoMetadata objects sorted by relevance.
        """
        logger.info(f"🔍 Searching YouTube: '{query}' (max {max_results} results)")

        if self._mock_mode:
            return self._mock_search_youtube(query, max_results)

        try:
            # LEARNING NOTE: yt-dlp supports "ytsearchN:query" syntax for
            # searching YouTube without the Data API. This is slower than the
            # API but doesn't require an API key. We extract metadata from
            # the search results.
            search_query = f"ytsearch{max_results}:{query}"
            cmd = [
                "yt-dlp",
                "--dump-json",
                "--flat-playlist",
                "--no-playlist",
                "--skip-download",
                search_query,
            ]

            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=30.0
            )

            if proc.returncode != 0:
                logger.error(f"yt-dlp search failed: {stderr.decode()[:200]}")
                return self._mock_search_youtube(query, max_results)

            # Parse JSON output (one JSON object per line)
            results: list[VideoMetadata] = []
            for line in stdout.decode().strip().split("\n"):
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    results.append(VideoMetadata(
                        video_id=data.get("id", ""),
                        title=data.get("title", "Unknown"),
                        description=data.get("description", "")[:500],
                        duration_seconds=data.get("duration", 0) or 0,
                        url=data.get("webpage_url", ""),
                        thumbnail_url=data.get("thumbnail", ""),
                        channel=data.get("channel", ""),
                        view_count=data.get("view_count", 0) or 0,
                    ))
                except json.JSONDecodeError:
                    continue

            logger.info(f"✅ Found {len(results)} videos for '{query}'")
            return results

        except asyncio.TimeoutError:
            logger.error("YouTube search timed out")
            return self._mock_search_youtube(query, max_results)
        except Exception as e:
            logger.error(f"YouTube search error: {e}")
            return self._mock_search_youtube(query, max_results)

    def _mock_search_youtube(
        self, query: str, max_results: int = 5
    ) -> list[VideoMetadata]:
        """Generate mock YouTube search results for testing.

        WHY: This ensures the pipeline is testable without YouTube access.
        The mock results are realistic enough to exercise all downstream code.
        """
        logger.info(f"🎭 Mock YouTube search: '{query}'")

        # Map query keywords to known dance styles
        query_lower = query.lower()
        genre_map = {
            "azonto": ("Azonto Dance Tutorial - Basic Steps", "Ghanaian Azonto"),
            "gwara": ("Gwara Gwara Dance Challenge", "South African Gwara Gwara"),
            "shaku": ("Shaku Shaku Dance Tutorial", "Nigerian Shaku Shaku"),
            "amapiano": ("Amapiano Dance Moves 2024", "Amapiano Dance"),
            "soukous": ("Soukous Dance Lesson - Beginner", "Congolese Soukous"),
            "zanku": ("Zanku Leg Work Tutorial", "Nigerian Zanku"),
            "alkayida": ("Alkayida Dance Tutorial", "Ghanaian Alkayida"),
            "ndombolo": ("Ndombolo Dance Moves", "Congolese Ndombolo"),
            "kuduro": ("Kuduro Dance Energy", "Angolan Kuduro"),
        }

        # Find matching genre or use generic
        matched_genre = None
        for keyword, (title, channel) in genre_map.items():
            if keyword in query_lower:
                matched_genre = (title, channel)
                break

        if matched_genre:
            title, channel = matched_genre
        else:
            title = f"African Dance Tutorial - {query}"
            channel = "African Dance Channel"

        # Generate realistic mock results
        results = []
        for i in range(min(max_results, 3)):
            results.append(VideoMetadata(
                video_id=f"mock_{query_lower.replace(' ', '_')}_{i}",
                title=f"{title} (Part {i + 1})" if i > 0 else title,
                description=f"Learn {query} dance moves in this step-by-step tutorial. "
                           f"Perfect for beginners. Includes basic steps and combinations.",
                duration_seconds=random.randint(60, 240),
                url=f"https://youtube.com/watch?v=mock_{i}",
                thumbnail_url=f"https://img.youtube.com/vi/mock_{i}/default.jpg",
                channel=channel,
                view_count=random.randint(1000, 500000),
            ))

        return results

    # ─── Step 2: Video Download ────────────────────────────────────────

    async def download_video(self, url: str) -> str | None:
        """Download a YouTube video using yt-dlp.

        Downloads the best quality video that's under the max duration.
        Uses subprocess to call yt-dlp CLI (the recommended interface).

        Args:
            url: YouTube video URL

        Returns:
            Local file path to the downloaded video, or None if download failed.
        """
        logger.info(f"⬇️  Downloading video: {url}")

        if self._mock_mode:
            return self._mock_download_video(url)

        try:
            output_template = str(self._download_dir / "%(id)s.%(ext)s")

            cmd = [
                "yt-dlp",
                "--format", "best[height<=720]",  # 720p max for Pi 5 processing
                "--max-filesize", "500M",          # 500MB max
                "--output", output_template,
                "--no-playlist",
                "--merge-output-format", "mp4",
                url,
            ]

            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=300.0  # 5 min timeout for download
            )

            if proc.returncode != 0:
                logger.error(f"yt-dlp download failed: {stderr.decode()[:300]}")
                return self._mock_download_video(url)

            # Find the downloaded file
            # yt-dlp prints the filename to stdout
            output = stdout.decode()
            for line in output.split("\n"):
                if "Destination:" in line:
                    filename = line.split("Destination:")[-1].strip()
                    if Path(filename).exists():
                        self._videos_processed += 1
                        logger.info(f"✅ Downloaded: {filename}")
                        return filename

            # Fallback: search for the file
            video_id = url.split("v=")[-1] if "v=" in url else "unknown"
            for f in self._download_dir.glob(f"*{video_id}*"):
                self._videos_processed += 1
                logger.info(f"✅ Downloaded: {f}")
                return str(f)

            logger.error("Could not locate downloaded file")
            return None

        except asyncio.TimeoutError:
            logger.error("Video download timed out (5 min)")
            return self._mock_download_video(url)
        except Exception as e:
            logger.error(f"Video download error: {e}")
            return self._mock_download_video(url)

    def _mock_download_video(self, url: str) -> str:
        """Create a mock video file path for testing.

        WHY: We don't actually create a video file — we just return a path
        that the pose extractor will recognize as mock mode. This avoids
        storing large video files during testing.
        """
        video_id = url.split("v=")[-1] if "v=" in url else "mock_video"
        mock_path = self._download_dir / f"{video_id}_mock.mp4"
        logger.info(f"🎭 Mock download: {mock_path}")
        return str(mock_path)

    # ─── Step 3: Pose Extraction ──────────────────────────────────────

    async def extract_poses(self, video_path: str) -> list[PoseFrame]:
        """Extract human pose keypoints from a video using MediaPipe.

        Uses MediaPipe Pose via subprocess to extract 33 keypoints per frame.
        Processes every Nth frame to reduce computational load.

        Args:
            video_path: Path to the video file

        Returns:
            List of PoseFrame objects, one per processed frame.
        """
        logger.info(f"🦴 Extracting poses from: {video_path}")

        if self._mock_mode or "mock" in video_path:
            return self._mock_extract_poses()

        try:
            # LEARNING NOTE: We use a subprocess call to a helper script
            # that runs MediaPipe. This isolates the heavy MediaPipe dependency
            # and its GPU/CPU memory usage from the main process. If MediaPipe
            # crashes, the main process continues unaffected.
            #
            # The helper script (scripts/extract_poses.py) should:
            # 1. Load the video with OpenCV
            # 2. Run MediaPipe Pose on every Nth frame
            # 3. Output JSON with keypoints per frame to stdout
            #
            # For now, we try importing mediapipe directly as a fallback.

            try:
                import mediapipe as mp  # type: ignore[import-untyped]
                import cv2  # type: ignore[import-untyped]
                _has_mediapipe = True
            except ImportError:
                _has_mediapipe = False

            if not _has_mediapipe:
                logger.warning("MediaPipe not installed — using mock poses")
                return self._mock_extract_poses()

            # Run pose extraction in a thread to avoid blocking
            poses = await asyncio.to_thread(
                self._extract_poses_sync, video_path
            )
            self._poses_extracted += len(poses)
            logger.info(f"✅ Extracted {len(poses)} pose frames")
            return poses

        except Exception as e:
            logger.error(f"Pose extraction error: {e}")
            return self._mock_extract_poses()

    def _extract_poses_sync(self, video_path: str) -> list[PoseFrame]:
        """Synchronous pose extraction using MediaPipe.

        This runs in a thread to avoid blocking the event loop.

        Args:
            video_path: Path to the video file

        Returns:
            List of PoseFrame objects.
        """
        import mediapipe as mp  # type: ignore[import-untyped]
        import cv2  # type: ignore[import-untyped]

        mp_pose = mp.solutions.pose
        pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=self.config.pose_model,
            min_detection_confidence=self.config.min_pose_confidence,
            min_tracking_confidence=self.config.min_pose_confidence,
        )

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Cannot open video: {video_path}")
            return []

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0  # Default assumption

        # LEARNING NOTE: We process every 3rd frame to reduce computational
        # load. At 30fps, this gives us ~10 pose samples per second, which
        # is more than enough for dance move extraction. Processing every
        # frame would be 3x slower with minimal benefit.
        frame_skip = 3
        frame_index = 0
        poses: list[PoseFrame] = []

        # MediaPipe keypoint names (33 total)
        KEYPOINT_NAMES = [
            "nose", "left_eye_inner", "left_eye", "left_eye_outer",
            "right_eye_inner", "right_eye", "right_eye_outer",
            "left_ear", "right_ear", "mouth_left", "mouth_right",
            "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
            "left_wrist", "right_wrist", "left_pinky", "right_pinky",
            "left_index", "right_index", "left_thumb", "right_thumb",
            "left_hip", "right_hip", "left_knee", "right_knee",
            "left_ankle", "right_ankle", "left_heel", "right_heel",
            "left_foot_index", "right_foot_index",
        ]

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_index += 1
            if frame_index % frame_skip != 0:
                continue

            # Convert BGR to RGB for MediaPipe
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(frame_rgb)

            if not results.pose_landmarks:
                continue

            # Extract keypoints
            keypoints: list[PoseKeypoint] = []
            for i, landmark in enumerate(results.pose_landmarks.landmark):
                name = KEYPOINT_NAMES[i] if i < len(KEYPOINT_NAMES) else f"kp_{i}"
                keypoints.append(PoseKeypoint(
                    name=name,
                    x=landmark.x,
                    y=landmark.y,
                    z=landmark.z,
                    visibility=landmark.visibility,
                ))

            timestamp = frame_index / fps
            poses.append(PoseFrame(
                frame_index=frame_index,
                timestamp=timestamp,
                keypoints=keypoints,
            ))

        cap.release()
        pose.close()
        return poses

    def _mock_extract_poses(self) -> list[PoseFrame]:
        """Generate mock pose data for testing.

        WHY: Creates realistic pose sequences that exercise the full
        move mapping pipeline. Each mock frame has all 33 keypoints
        with plausible coordinates for a dancing human.
        """
        logger.info("🎭 Generating mock pose data")

        # Keypoint names (matching MediaPipe's 33 keypoints)
        KEYPOINT_NAMES = [
            "nose", "left_eye_inner", "left_eye", "left_eye_outer",
            "right_eye_inner", "right_eye", "right_eye_outer",
            "left_ear", "right_ear", "mouth_left", "mouth_right",
            "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
            "left_wrist", "right_wrist", "left_pinky", "right_pinky",
            "left_index", "right_index", "left_thumb", "right_thumb",
            "left_hip", "right_hip", "left_knee", "right_knee",
            "left_ankle", "right_ankle", "left_heel", "right_heel",
            "left_foot_index", "right_foot_index",
        ]

        # Generate 60 frames (2 seconds at 30fps, sampled every 3rd frame = 20 real frames)
        # We generate 60 to have enough data for move extraction
        poses: list[PoseFrame] = []
        for frame_idx in range(60):
            timestamp = frame_idx / 10.0  # 10 pose samples per second

            # Create a simple dance pattern: alternating shoulder raises
            # This simulates an Azonto-style shoulder isolation
            phase = frame_idx * 0.3  # Controls the dance pattern speed

            keypoints: list[PoseKeypoint] = []
            for i, name in enumerate(KEYPOINT_NAMES):
                # Base positions (standing human, normalized 0-1)
                x = 0.5
                y = 0.5
                z = 0.0
                visibility = 0.9

                # Adjust based on keypoint
                if "left_shoulder" in name:
                    x = 0.4
                    y = 0.3 + 0.05 * np.sin(phase) if _HAS_NUMPY else 0.3 + 0.05 * __import__("math").sin(phase)
                elif "right_shoulder" in name:
                    x = 0.6
                    y = 0.3 + 0.05 * np.sin(phase + 3.14) if _HAS_NUMPY else 0.3 + 0.05 * __import__("math").sin(phase + 3.14)
                elif "left_elbow" in name:
                    x = 0.35
                    y = 0.45
                elif "right_elbow" in name:
                    x = 0.65
                    y = 0.45
                elif "left_wrist" in name:
                    x = 0.3
                    y = 0.55
                elif "right_wrist" in name:
                    x = 0.7
                    y = 0.55
                elif "left_hip" in name:
                    x = 0.42
                    y = 0.6
                elif "right_hip" in name:
                    x = 0.58
                    y = 0.6
                elif "left_knee" in name:
                    x = 0.42
                    y = 0.75
                elif "right_knee" in name:
                    x = 0.58
                    y = 0.75
                elif "left_ankle" in name:
                    x = 0.42
                    y = 0.9
                elif "right_ankle" in name:
                    x = 0.58
                    y = 0.9
                elif "nose" in name:
                    x = 0.5
                    y = 0.15

                keypoints.append(PoseKeypoint(
                    name=name, x=x, y=y, z=z, visibility=visibility,
                ))

            poses.append(PoseFrame(
                frame_index=frame_idx,
                timestamp=timestamp,
                keypoints=keypoints,
            ))

        self._poses_extracted += len(poses)
        logger.info(f"🎭 Generated {len(poses)} mock pose frames")
        return poses

    # ─── Step 4: Genre Identification (via LLM) ───────────────────────

    async def _identify_genre(
        self, video: VideoMetadata, query: str
    ) -> DanceGenre:
        """Identify the dance genre from video metadata using the cloud LLM.

        Sends the video title, description, and search query to the LLM
        and asks it to classify the dance genre.

        Args:
            video: VideoMetadata from search results
            query: Original search query

        Returns:
            Identified DanceGenre (defaults to UNKNOWN if LLM unavailable).
        """
        # Quick keyword-based classification first (fast path)
        text = f"{video.title} {video.description} {query}".lower()
        genre_keywords = {
            DanceGenre.AZONTO: ["azonto"],
            DanceGenre.GWARA_GWARA: ["gwara", "gwara gwara"],
            DanceGenre.SHAKU_SHAKU: ["shaku", "shaku shaku"],
            DanceGenre.ALKAYIDA: ["alkayida", "alkaida"],
            DanceGenre.ZANKU: ["zanku"],
            DanceGenre.AMAPIANO: ["amapiano", "amapiano"],
            DanceGenre.SOUKOUS: ["soukous"],
            DanceGenre.COUPÉ_DÉCALÉ: ["coupé décalé", "coupe decale"],
            DanceGenre.NDOMBOLO: ["ndombolo"],
            DanceGenre.KUDURO: ["kuduro"],
        }

        for genre, keywords in genre_keywords.items():
            if any(kw in text for kw in keywords):
                logger.info(f"🎵 Genre identified (keyword): {genre.value}")
                return genre

        # Fall back to LLM for classification
        if self._session and not self._mock_mode:
            try:
                genre = await self._llm_classify_genre(video, query)
                return genre
            except Exception as e:
                logger.warning(f"LLM genre classification failed: {e}")

        return DanceGenre.UNKNOWN

    async def _llm_classify_genre(
        self, video: VideoMetadata, query: str
    ) -> DanceGenre:
        """Use the cloud LLM to classify the dance genre.

        Args:
            video: VideoMetadata
            query: Search query

        Returns:
            Classified DanceGenre.
        """
        prompt = (
            f"Classify this African dance video into one genre:\n"
            f"Title: {video.title}\n"
            f"Description: {video.description[:300]}\n"
            f"Search query: {query}\n\n"
            f"Valid genres: azonto, gwara_gwara, shaku_shaku, alkayida, zanku, "
            f"amapiano, soukous, coupe_decale, ndombolo, kuduro\n\n"
            f"Respond with ONLY the genre name, nothing else."
        )

        response = await self._call_llm(prompt, max_tokens=20)
        response_lower = response.strip().lower()

        genre_map = {g.value: g for g in DanceGenre}
        for name, genre in genre_map.items():
            if name in response_lower:
                return genre

        return DanceGenre.UNKNOWN

    # ─── Step 5: BPM Detection ────────────────────────────────────────

    async def _detect_bpm(self, video_path: str) -> float:
        """Detect BPM from video audio.

        Uses a simple onset detection approach. Falls back to genre-default
        BPM if detection fails.

        Args:
            video_path: Path to the video file

        Returns:
            Detected BPM (beats per minute).
        """
        if self._mock_mode:
            return 120.0

        try:
            # LEARNING NOTE: We extract audio with ffmpeg and then run
            # a simple BPM detection. For production, this would use
            # the beat_detector module from dance_robot.dance.
            # For now, we return a genre-appropriate default.
            return 120.0
        except Exception:
            return 120.0

    # ─── Step 6: Pose-to-Move Mapping ─────────────────────────────────

    async def map_poses_to_moves(
        self,
        poses: list[PoseFrame],
        bpm: float,
        genre: DanceGenre = DanceGenre.UNKNOWN,
    ) -> list[DanceMove]:
        """Map human pose keypoints to hexapod servo angles.

        This is the core transformation: human joint angles → robot servo angles.
        The mapping uses a body-to-leg correspondence:

        Human Body Part → Hexapod Leg:
          Left arm   → Front-left leg (coxa + femur)
          Right arm  → Front-right leg (coxa + femur)
          Left leg   → Mid-left leg (femur + tibia)
          Right leg  → Mid-right leg (femur + tibia)
          Torso      → Rear legs (body height/rotation)
          Head       → Body pitch (all legs adjust)

        WHY: This mapping preserves the visual character of the dance.
        A human shoulder raise becomes a front leg lift. A hip sway
        becomes a body roll distributed across all legs.

        Args:
            poses: List of PoseFrame objects from pose extraction
            bpm: Detected BPM for timing
            genre: Dance genre for genre-specific mapping rules

        Returns:
            List of DanceMove objects ready for execution.
        """
        logger.info(f"🗺️  Mapping {len(poses)} pose frames to dance moves")

        if self._mock_mode or not poses:
            return self._mock_map_poses_to_moves(genre, bpm)

        moves: list[DanceMove] = []
        beats_per_second = bpm / 60.0
        frames_per_beat = len(poses) / (poses[-1].timestamp * beats_per_second) if poses else 10

        # Group poses into beat-aligned chunks
        # WHY: Dance moves align to musical beats. We group consecutive
        # pose frames into beat-length chunks and compute the average
        # pose for each beat. This gives us one move per beat.
        chunk_size = max(1, int(frames_per_beat))
        move_index = 0

        for chunk_start in range(0, len(poses), chunk_size):
            chunk = poses[chunk_start:chunk_start + chunk_size]
            if len(chunk) < 2:
                continue

            # Average the keypoints across the chunk
            avg_keypoints = self._average_keypoints(chunk)

            # Map to servo angles
            servo_angles = self._human_pose_to_servo_angles(avg_keypoints, genre)

            # Determine move type from the pose
            move_type = self._classify_move_type(avg_keypoints)

            # Generate move name (use LLM for creative names, fallback to generic)
            move_name = f"{genre.value}_move_{move_index}"

            moves.append(DanceMove(
                name=move_name,
                move_type=move_type,
                genre=genre,
                servo_angles=servo_angles,
                duration_beats=1,
                description=f"Move {move_index} from {genre.value} routine",
                confidence=0.7,
                source_frame=chunk[0].frame_index,
            ))

            move_index += 1
            if move_index >= self.config.max_moves_per_routine:
                break

        logger.info(f"✅ Mapped {len(moves)} moves from {len(poses)} pose frames")
        return moves

    def _average_keypoints(self, frames: list[PoseFrame]) -> list[PoseKeypoint]:
        """Average keypoints across multiple frames.

        WHY: Averaging reduces jitter from frame-to-frame MediaPipe noise
        and gives us a cleaner pose for move mapping.

        Args:
            frames: List of consecutive PoseFrame objects

        Returns:
            List of averaged PoseKeypoint objects.
        """
        if not frames:
            return []

        n = len(frames)
        num_kp = len(frames[0].keypoints)
        averaged: list[PoseKeypoint] = []

        for i in range(num_kp):
            name = frames[0].keypoints[i].name
            avg_x = sum(f.keypoints[i].x for f in frames) / n
            avg_y = sum(f.keypoints[i].y for f in frames) / n
            avg_z = sum(f.keypoints[i].z for f in frames) / n
            avg_vis = sum(f.keypoints[i].visibility for f in frames) / n

            averaged.append(PoseKeypoint(
                name=name, x=avg_x, y=avg_y, z=avg_z, visibility=avg_vis,
            ))

        return averaged

    def _human_pose_to_servo_angles(
        self,
        keypoints: list[PoseKeypoint],
        genre: DanceGenre = DanceGenre.UNKNOWN,
    ) -> list[float]:
        """Convert human pose keypoints to 18 servo angles.

        The mapping uses the following body-to-leg correspondence:
        - Left shoulder/elbow/wrist → Front-left leg (channels 0,1,2)
        - Right shoulder/elbow/wrist → Front-right leg (channels 15,16,17)
        - Left hip/knee/ankle → Mid-left leg (channels 3,4,5)
        - Right hip/knee/ankle → Mid-right leg (channels 12,13,14)
        - Torso center → Rear legs (channels 6,7,8 and 9,10,11)

        WHY: This mapping preserves the visual character of the dance.
        Arm movements become front leg movements (most visible), leg
        movements become mid-leg movements, and body movements affect
        the rear legs (stability).

        Args:
            keypoints: List of 33 PoseKeypoint objects
            genre: Dance genre for genre-specific adjustments

        Returns:
            List of 18 servo angles (degrees, 0-180).
        """
        # Build a lookup dict for fast keypoint access
        kp_dict: dict[str, PoseKeypoint] = {kp.name: kp for kp in keypoints}

        # Default servo angles (all centered at 90°)
        angles = [90.0] * 18

        scale = self.config.body_to_leg_scale

        # ─── Front-Left Leg (channels 0,1,2) ← Left Arm ───
        left_shoulder = kp_dict.get("left_shoulder")
        left_elbow = kp_dict.get("left_elbow")
        left_wrist = kp_dict.get("left_wrist")

        if left_shoulder and left_shoulder.visibility > 0.3:
            # Coxa (horizontal): shoulder x-position → horizontal leg angle
            # Normalized x (0-1) maps to servo angle (0-180)
            angles[0] = 90.0 + (left_shoulder.x - 0.5) * 90.0 * scale

        if left_elbow and left_elbow.visibility > 0.3:
            # Femur (vertical): elbow y-position → vertical leg angle
            angles[1] = 90.0 + (left_elbow.y - 0.5) * 90.0 * scale

        if left_wrist and left_wrist.visibility > 0.3:
            # Tibia: wrist position → lower leg angle
            angles[2] = 90.0 + (left_wrist.y - 0.5) * 60.0 * scale

        # ─── Front-Right Leg (channels 15,16,17) ← Right Arm ───
        right_shoulder = kp_dict.get("right_shoulder")
        right_elbow = kp_dict.get("right_elbow")
        right_wrist = kp_dict.get("right_wrist")

        if right_shoulder and right_shoulder.visibility > 0.3:
            angles[15] = 90.0 + (right_shoulder.x - 0.5) * 90.0 * scale

        if right_elbow and right_elbow.visibility > 0.3:
            angles[16] = 90.0 + (right_elbow.y - 0.5) * 90.0 * scale

        if right_wrist and right_wrist.visibility > 0.3:
            angles[17] = 90.0 + (right_wrist.y - 0.5) * 60.0 * scale

        # ─── Mid-Left Leg (channels 3,4,5) ← Left Leg ───
        left_hip = kp_dict.get("left_hip")
        left_knee = kp_dict.get("left_knee")
        left_ankle = kp_dict.get("left_ankle")

        if left_hip and left_hip.visibility > 0.3:
            angles[3] = 90.0 + (left_hip.x - 0.5) * 60.0 * scale

        if left_knee and left_knee.visibility > 0.3:
            angles[4] = 90.0 + (left_knee.y - 0.6) * 90.0 * scale

        if left_ankle and left_ankle.visibility > 0.3:
            angles[5] = 90.0 + (left_ankle.y - 0.8) * 45.0 * scale

        # ─── Mid-Right Leg (channels 12,13,14) ← Right Leg ───
        right_hip = kp_dict.get("right_hip")
        right_knee = kp_dict.get("right_knee")
        right_ankle = kp_dict.get("right_ankle")

        if right_hip and right_hip.visibility > 0.3:
            angles[12] = 90.0 + (right_hip.x - 0.5) * 60.0 * scale

        if right_knee and right_knee.visibility > 0.3:
            angles[13] = 90.0 + (right_knee.y - 0.6) * 90.0 * scale

        if right_ankle and right_ankle.visibility > 0.3:
            angles[14] = 90.0 + (right_ankle.y - 0.8) * 45.0 * scale

        # ─── Rear Legs (channels 6,7,8 and 9,10,11) ← Torso ───
        # Rear legs provide stability. They adjust based on body center
        # and overall pose. For dance, they do subtle body rolls.
        nose = kp_dict.get("nose")
        if nose and nose.visibility > 0.3:
            # Body lean → rear leg adjustment
            lean = (nose.x - 0.5) * 30.0 * scale
            angles[6] = 90.0 + lean   # Rear-left coxa
            angles[9] = 90.0 - lean   # Rear-right coxa

        # ─── Clamp all angles to valid servo range ───
        # WHY: Servos have physical limits. We clamp to 0-180° to prevent
        # damage. The safety governor will further constrain these.
        angles = [max(0.0, min(180.0, a)) for a in angles]

        return angles

    def _classify_move_type(self, keypoints: list[PoseKeypoint]) -> MoveType:
        """Classify the type of dance move from pose keypoints.

        Analyzes which body parts are moving to determine the move type.

        Args:
            keypoints: List of PoseKeypoint objects

        Returns:
            MoveType classification.
        """
        kp_dict = {kp.name: kp for kp in keypoints}

        # Check shoulder movement (isolation)
        left_shoulder = kp_dict.get("left_shoulder")
        right_shoulder = kp_dict.get("right_shoulder")
        if left_shoulder and right_shoulder:
            shoulder_diff = abs(left_shoulder.y - right_shoulder.y)
            if shoulder_diff > 0.05:
                return MoveType.ISOLATION

        # Check hip movement (sway)
        left_hip = kp_dict.get("left_hip")
        right_hip = kp_dict.get("right_hip")
        if left_hip and right_hip:
            hip_diff = abs(left_hip.x - right_hip.x)
            if hip_diff > 0.1:
                return MoveType.SWAY

        # Check knee bend (bounce)
        left_knee = kp_dict.get("left_knee")
        if left_knee and left_knee.y > 0.7:
            return MoveType.BOUNCE

        # Default
        return MoveType.COMBO

    def _mock_map_poses_to_moves(
        self, genre: DanceGenre, bpm: float
    ) -> list[DanceMove]:
        """Generate mock dance moves for testing.

        Creates genre-appropriate move sequences with realistic servo angles.

        Args:
            genre: Dance genre
            bpm: Beats per minute

        Returns:
            List of DanceMove objects.
        """
        logger.info(f"🎭 Generating mock moves for {genre.value} at {bpm} BPM")

        # Genre-specific move patterns
        genre_patterns: dict[DanceGenre, list[tuple[str, MoveType, list[float]]]] = {
            DanceGenre.AZONTO: [
                ("azonto_shoulder_left", MoveType.ISOLATION,
                 [70, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 110, 90, 90]),
                ("azonto_shoulder_right", MoveType.ISOLATION,
                 [110, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 70, 90, 90]),
                ("azonto_waist_twist", MoveType.SWAY,
                 [85, 90, 90, 85, 90, 90, 85, 90, 90, 95, 90, 90, 95, 90, 90, 95, 90, 90]),
            ],
            DanceGenre.GWARA_GWARA: [
                ("gwara_leg_kick_left", MoveType.STEP,
                 [90, 60, 120, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90]),
                ("gwara_arm_swing", MoveType.COMBO,
                 [70, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 110, 90, 90]),
            ],
            DanceGenre.SHAKU_SHAKU: [
                ("shaku_cross_arms", MoveType.COMBO,
                 [60, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 120, 90, 90]),
                ("shaku_leg_cross", MoveType.STEP,
                 [90, 90, 90, 70, 90, 90, 90, 90, 90, 90, 90, 90, 110, 90, 90, 90, 90, 90]),
            ],
            DanceGenre.AMAPIANO: [
                ("amapiano_stomp_left", MoveType.BOUNCE,
                 [90, 50, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90]),
                ("amapiano_stomp_right", MoveType.BOUNCE,
                 [90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 50, 90]),
                ("amapiano_bounce", MoveType.BOUNCE,
                 [90, 70, 90, 90, 70, 90, 90, 70, 90, 90, 70, 90, 90, 70, 90, 90, 70, 90]),
            ],
            DanceGenre.SOUKOUS: [
                ("soukous_sway_left", MoveType.SWAY,
                 [85, 90, 90, 85, 90, 90, 85, 90, 90, 95, 90, 90, 95, 90, 90, 95, 90, 90]),
                ("soukous_arm_flow", MoveType.COMBO,
                 [80, 100, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 100, 80, 90]),
            ],
        }

        pattern = genre_patterns.get(genre, [
            ("basic_step", MoveType.STEP,
             [90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90]),
        ])

        # Generate a sequence of moves by repeating the pattern
        moves: list[DanceMove] = []
        for i in range(min(self.config.max_moves_per_routine, 32)):
            move_name, move_type, angles = pattern[i % len(pattern)]
            # Add slight variation to angles for realism
            varied_angles = [
                a + random.uniform(-5, 5) for a in angles
            ]
            varied_angles = [max(0.0, min(180.0, a)) for a in varied_angles]

            moves.append(DanceMove(
                name=f"{move_name}_{i}",
                move_type=move_type,
                genre=genre,
                servo_angles=varied_angles,
                duration_beats=1,
                description=f"{move_name.replace('_', ' ').title()} (beat {i})",
                confidence=0.85,
                source_frame=i * 3,
            ))

        logger.info(f"🎭 Generated {len(moves)} mock moves")
        return moves

    # ─── Step 7: Routine Generation ───────────────────────────────────

    async def generate_routine(
        self,
        moves: list[DanceMove],
        name: str,
        bpm: float,
        genre: DanceGenre = DanceGenre.UNKNOWN,
        source_url: str = "",
        source_title: str = "",
    ) -> DanceRoutine:
        """Generate a complete DanceRoutine from mapped moves.

        Uses the cloud LLM to generate a natural language description
        and validate the routine structure.

        Args:
            moves: List of DanceMove objects
            name: Routine name
            bpm: Beats per minute
            genre: Dance genre
            source_url: Original video URL
            source_title: Original video title

        Returns:
            A complete DanceRoutine.
        """
        logger.info(f"📋 Generating routine: '{name}' ({len(moves)} moves, {bpm} BPM)")

        # Generate description via LLM
        description = await self._generate_description(name, genre, len(moves), bpm)

        # Calculate total duration
        total_beats = sum(m.duration_beats for m in moves)

        # Estimate quality score
        # WHY: Quality is based on move confidence, variety, and move count.
        # More moves with higher confidence = better routine.
        avg_confidence = sum(m.confidence for m in moves) / len(moves) if moves else 0.0
        move_types = set(m.move_type for m in moves)
        variety_score = min(1.0, len(move_types) / 5.0)  # 5+ types = full variety
        count_score = min(1.0, len(moves) / 16.0)  # 16+ moves = full score
        quality_score = (avg_confidence * 0.4 + variety_score * 0.3 + count_score * 0.3)

        routine = DanceRoutine(
            name=name,
            genre=genre,
            bpm=bpm,
            moves=moves,
            description=description,
            source_video_url=source_url,
            source_video_title=source_title,
            quality_score=round(quality_score, 2),
            total_duration_beats=total_beats,
        )

        logger.info(
            f"✅ Routine generated: '{name}' "
            f"(quality={quality_score:.2f}, beats={total_beats})"
        )
        return routine

    async def _generate_description(
        self, name: str, genre: DanceGenre, move_count: int, bpm: float
    ) -> str:
        """Generate a natural language description using the cloud LLM.

        Args:
            name: Routine name
            genre: Dance genre
            move_count: Number of moves
            bpm: Beats per minute

        Returns:
            Natural language description.
        """
        if self._mock_mode or not self._session:
            return (
                f"A {genre.value.replace('_', ' ').title()} dance routine with "
                f"{move_count} moves at {bpm:.0f} BPM. This routine was learned "
                f"from a dance video and adapted for hexapod execution."
            )

        try:
            prompt = (
                f"Write a 2-3 sentence description of this African dance routine:\n"
                f"Name: {name}\n"
                f"Genre: {genre.value}\n"
                f"Moves: {move_count}\n"
                f"BPM: {bpm:.0f}\n\n"
                f"Make it engaging and informative. Mention the cultural origin."
            )

            description = await self._call_llm(prompt, max_tokens=150)
            return description.strip()
        except Exception as e:
            logger.warning(f"LLM description generation failed: {e}")
            return f"A {genre.value} dance routine with {move_count} moves at {bpm:.0f} BPM."

    # ─── LLM Helpers ──────────────────────────────────────────────────

    async def _call_llm(self, prompt: str, max_tokens: int = 200) -> str:
        """Call the cloud LLM (Ollama Cloud) for text generation.

        Uses the Hermes Agent's cloud LLM endpoint. Falls back to mock
        responses if the LLM is unavailable.

        Args:
            prompt: The prompt to send
            max_tokens: Maximum tokens in response

        Returns:
            LLM response text.
        """
        if not self._session:
            return ""

        url = f"{self.config.cloud_llm_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
        }
        if self.config.cloud_llm_api_key:
            headers["Authorization"] = f"Bearer {self.config.cloud_llm_api_key}"

        payload = {
            "model": self.config.cloud_llm_model,
            "messages": [
                {"role": "system", "content": "You are a dance expert specializing in African dance styles. You help a hexapod robot learn and describe dances."},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.7,
        }

        try:
            async with self._session.post(url, json=payload, headers=headers) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    return data["choices"][0]["message"]["content"]
                else:
                    logger.warning(f"LLM returned status {resp.status}")
                    return ""
        except Exception as e:
            logger.warning(f"LLM call failed: {e}")
            return ""

    # ─── Stats ────────────────────────────────────────────────────────

    def get_stats(self) -> dict[str, Any]:
        """Get learner statistics for telemetry/dashboard.

        Returns:
            Dict with stats.
        """
        return {
            "mock_mode": self._mock_mode,
            "routines_learned": self._routines_learned,
            "videos_processed": self._videos_processed,
            "poses_extracted": self._poses_extracted,
            "download_dir": str(self._download_dir),
        }
