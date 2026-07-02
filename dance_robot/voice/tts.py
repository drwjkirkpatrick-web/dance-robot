# tts.py — Text-to-Speech for the dance robot
#
# This module handles:
# 1. Converting text responses to speech
# 2. Playing audio through the Pi's audio output (speaker/headphones)
# 3. Voice selection per context (different voice for dance vs safety)
#
# Providers:
# - edge-tts (default, free): Microsoft Edge's online TTS. High quality,
#   many voices, no API key needed. Requires internet.
# - openai: OpenAI's TTS API. High quality, requires API key.
# - elevenlabs: ElevenLabs TTS. Best quality, requires API key.
#
# In MOCK mode, text is just logged (no audio output). This allows testing
# the voice pipeline without a speaker.
#
# LEARNING NOTE: edge-tts is an async library that streams audio from
# Microsoft's free TTS service. It's perfect for the Pi because:
# 1. No model to load (saves RAM)
# 2. High quality neural voices
# 3. Low latency (streaming)
# 4. Free, no API key
# The downside is it requires internet connectivity.
#
# Voice selection per context:
# - Dance announcements: Energetic voice (en-US-AriaNeural or similar)
# - Safety warnings: Authoritative voice (en-US-GuyNeural or similar)
# - Learning status: Calm, informative voice
# - Greetings: Friendly, warm voice
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import asyncio
import io
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger


# ─── Data Classes ─────────────────────────────────────────────────────────


@dataclass
class TTSConfig:
    """Configuration for text-to-speech.

    Attributes:
        enabled: Whether TTS is active
        provider: "edge", "openai", or "elevenlabs"
        voice: Default voice name (provider-specific)
        rate: Speech rate adjustment (-50 to +50 for edge-tts)
        pitch: Pitch adjustment (-50 to +50 for edge-tts)
        mock_mode: If True, logs text instead of speaking
        dance_voice: Voice for dance announcements
        safety_voice: Voice for safety warnings
        learning_voice: Voice for learning status
        greeting_voice: Voice for greetings
    """
    enabled: bool = True
    provider: str = "edge"
    voice: str = "en-US-AriaNeural"
    rate: int = 0
    pitch: int = 0
    mock_mode: bool = False
    dance_voice: str = "en-US-AriaNeural"
    safety_voice: str = "en-US-GuyNeural"
    learning_voice: str = "en-US-JennyNeural"
    greeting_voice: str = "en-US-AriaNeural"


# ─── TextToSpeech ─────────────────────────────────────────────────────────


class TextToSpeech:
    """Text-to-speech output for the dance robot.

    Converts text responses to speech and plays them through the audio
    output. Supports multiple providers and context-aware voice selection.

    Lifecycle:
        tts = TextToSpeech(config)
        await tts.start()
        await tts.speak("Let's dance!")
        await tts.stop()

    In MOCK mode, speak() just logs the text — no audio is played.

    Attributes:
        config: TTSConfig instance
        _is_speaking: Whether TTS is currently producing speech
        _speak_count: Number of speak() calls
        _mock_mode: True if running without audio hardware
        _audio_player: Audio output handle
    """

    def __init__(self, config: TTSConfig | None = None) -> None:
        """Initialize the TTS module.

        Args:
            config: TTSConfig instance. If None, uses defaults.
        """
        self.config: TTSConfig = config or TTSConfig()

        # State
        self._is_speaking: bool = False
        self._speak_count: int = 0
        self._mock_mode: bool = (
            self.config.mock_mode
            or not self.config.enabled
        )
        self._running: bool = False

        # Audio player
        self._audio_player: Any = None

        # Check provider availability
        if not self._mock_mode:
            self._check_provider()

    def _check_provider(self) -> None:
        """Check if the configured TTS provider is available."""
        if self.config.provider == "edge":
            try:
                import edge_tts  # type: ignore[import-untyped]  # noqa: F401
                logger.debug("edge-tts package available")
            except ImportError:
                logger.warning("edge-tts not installed — falling back to MOCK mode")
                self._mock_mode = True
        elif self.config.provider == "openai":
            import os
            if not os.environ.get("OPENAI_API_KEY"):
                logger.warning("OPENAI_API_KEY not set — falling back to MOCK mode")
                self._mock_mode = True
        elif self.config.provider == "elevenlabs":
            import os
            if not os.environ.get("ELEVENLABS_API_KEY"):
                logger.warning("ELEVENLABS_API_KEY not set — falling back to MOCK mode")
                self._mock_mode = True

    async def start(self) -> None:
        """Start the TTS module.

        Initializes the audio player for playback.
        """
        if not self.config.enabled:
            logger.info("🔇 TTS disabled in config")
            return

        mode = "MOCK" if self._mock_mode else "REAL"
        logger.info(
            f"🔊 TTS starting ({mode} mode, provider={self.config.provider}, "
            f"voice={self.config.voice})"
        )

        if not self._mock_mode:
            await self._init_audio_player()

        self._running = True
        logger.info("✅ TTS active — ready to speak")

    async def stop(self) -> None:
        """Stop the TTS module."""
        logger.info("🔊 TTS shutting down...")
        self._running = False

        # Wait for current speech to finish
        if self._is_speaking:
            for _ in range(50):
                if not self._is_speaking:
                    break
                await asyncio.sleep(0.1)

        self._audio_player = None
        logger.info(f"TTS stopped (spoken={self._speak_count})")

    # ─── Public API ───────────────────────────────────────────────────

    async def speak(
        self,
        text: str,
        context: str = "general",
    ) -> None:
        """Speak the given text through the audio output.

        This is the main entry point. It converts text to speech and
        plays it. The method is async and returns when speech is complete.

        Args:
            text: The text to speak. Empty strings are ignored.
            context: Context for voice selection ("dance", "safety", "learning", "greeting", "general")

        Example:
            await tts.speak("Let's dance!", context="dance")
            await tts.speak("Obstacle detected. Stopping.", context="safety")
        """
        if not self._running or not self.config.enabled:
            return

        text = text.strip()
        if not text:
            return

        self._speak_count += 1
        self._is_speaking = True

        # Select voice based on context
        voice = self._select_voice(context)

        logger.info(f"🔊 Speaking [{context}]: '{text[:80]}...'")

        try:
            if self._mock_mode:
                # Mock mode — just log
                logger.info(f"🔊 [MOCK TTS] \"{text}\"")
                word_count = len(text.split())
                duration = max(0.5, word_count * 0.1)
                await asyncio.sleep(duration)
            else:
                await self._speak_real(text, voice)

        except Exception as e:
            logger.error(f"TTS error: {e}")
        finally:
            self._is_speaking = False

    async def speak_async(self, text: str, context: str = "general") -> None:
        """Speak text without waiting for completion.

        Fire-and-forget version of speak(). Useful when you don't want
        to block the caller.

        Args:
            text: The text to speak
            context: Context for voice selection
        """
        asyncio.create_task(self.speak(text, context))

    def _select_voice(self, context: str) -> str:
        """Select the appropriate voice for the context.

        WHY: Different contexts need different vocal tones. A safety
        warning should sound authoritative, while a dance announcement
        should sound energetic.

        Args:
            context: "dance", "safety", "learning", "greeting", or "general"

        Returns:
            Voice name string.
        """
        voice_map = {
            "dance": self.config.dance_voice,
            "safety": self.config.safety_voice,
            "learning": self.config.learning_voice,
            "greeting": self.config.greeting_voice,
        }
        return voice_map.get(context, self.config.voice)

    # ─── Audio Player ────────────────────────────────────────────────

    async def _init_audio_player(self) -> None:
        """Initialize the audio player for playback.

        Tries pygame first, then falls back to mpg123 command-line player.
        """
        try:
            import pygame  # type: ignore[import-untyped]
            pygame.mixer.init()
            self._audio_player = pygame.mixer
            logger.debug("Audio player: pygame.mixer initialized")
        except ImportError:
            logger.debug("pygame not installed — will try mpg123 for playback")
            self._audio_player = "mpg123"
        except Exception as e:
            logger.warning(f"pygame.mixer init failed: {e} — will try mpg123")
            self._audio_player = "mpg123"

    # ─── Real Speech Generation ──────────────────────────────────────

    async def _speak_real(self, text: str, voice: str) -> None:
        """Generate and play speech in real mode.

        Args:
            text: The text to speak
            voice: Voice name to use
        """
        if self.config.provider == "edge":
            await self._speak_edge(text, voice)
        elif self.config.provider == "openai":
            await self._speak_openai(text)
        elif self.config.provider == "elevenlabs":
            await self._speak_elevenlabs(text)
        else:
            logger.error(f"Unknown TTS provider: {self.config.provider}")

    async def _speak_edge(self, text: str, voice: str) -> None:
        """Generate speech using edge-tts.

        Args:
            text: The text to speak
            voice: Voice name
        """
        import edge_tts  # type: ignore[import-untyped]

        # Build rate string (e.g., "+0%", "-10%")
        rate_str = f"{self.config.rate:+d}%"
        pitch_str = f"{self.config.pitch:+d}Hz"

        communicate = edge_tts.Communicate(
            text, voice,
            rate=rate_str,
            pitch=pitch_str,
        )

        audio_buffer = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_buffer.write(chunk["data"])

        audio_buffer.seek(0)
        await self._play_audio(audio_buffer.read())

    async def _speak_openai(self, text: str) -> None:
        """Generate speech using OpenAI's TTS API.

        Args:
            text: The text to speak
        """
        import os

        try:
            import aiohttp
        except ImportError:
            logger.error("aiohttp required for OpenAI TTS")
            return

        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            logger.error("OPENAI_API_KEY not set")
            return

        async with aiohttp.ClientSession() as session:
            async with session.post(
                "https://api.openai.com/v1/audio/speech",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "tts-1",
                    "input": text,
                    "voice": "alloy",
                    "response_format": "mp3",
                },
                timeout=aiohttp.ClientTimeout(total=30.0),
            ) as resp:
                if resp.status == 200:
                    audio_data = await resp.read()
                    await self._play_audio(audio_data)
                else:
                    logger.error(f"OpenAI TTS returned status {resp.status}")

    async def _speak_elevenlabs(self, text: str) -> None:
        """Generate speech using ElevenLabs TTS API.

        Args:
            text: The text to speak
        """
        import os

        try:
            import aiohttp
        except ImportError:
            logger.error("aiohttp required for ElevenLabs TTS")
            return

        api_key = os.environ.get("ELEVENLABS_API_KEY", "")
        voice_id = os.environ.get("ELEVENLABS_VOICE_ID", "")
        if not api_key or not voice_id:
            logger.error("ELEVENLABS_API_KEY or ELEVENLABS_VOICE_ID not set")
            return

        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
                headers={
                    "xi-api-key": api_key,
                    "Content-Type": "application/json",
                },
                json={
                    "text": text,
                    "model_id": "eleven_monolingual_v1",
                },
                timeout=aiohttp.ClientTimeout(total=30.0),
            ) as resp:
                if resp.status == 200:
                    audio_data = await resp.read()
                    await self._play_audio(audio_data)
                else:
                    logger.error(f"ElevenLabs TTS returned status {resp.status}")

    # ─── Audio Playback ───────────────────────────────────────────────

    async def _play_audio(self, audio_data: bytes) -> None:
        """Play audio data through the audio output.

        Args:
            audio_data: Audio bytes (MP3 format)
        """
        if self._audio_player is None:
            logger.warning("No audio player available — skipping playback")
            return

        if self._audio_player == "mpg123":
            await self._play_with_mpg123(audio_data)
        elif hasattr(self._audio_player, "music"):
            await self._play_with_pygame(audio_data)
        else:
            logger.warning(f"Unknown audio player: {type(self._audio_player)}")

    async def _play_with_pygame(self, audio_data: bytes) -> None:
        """Play audio using pygame.mixer.

        Args:
            audio_data: MP3 audio bytes
        """
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            f.write(audio_data)
            temp_path = f.name

        try:
            self._audio_player.music.load(temp_path)
            self._audio_player.music.play()

            while self._audio_player.music.get_busy():
                await asyncio.sleep(0.1)

        except Exception as e:
            logger.error(f"pygame playback error: {e}")
        finally:
            try:
                Path(temp_path).unlink()
            except Exception:
                pass

    async def _play_with_mpg123(self, audio_data: bytes) -> None:
        """Play MP3 audio using mpg123 command-line player.

        Args:
            audio_data: MP3 audio bytes
        """
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            f.write(audio_data)
            temp_path = f.name

        try:
            proc = await asyncio.create_subprocess_exec(
                "mpg123", "-q", temp_path,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await proc.wait()
        except FileNotFoundError:
            logger.error("mpg123 not installed — install with: sudo apt install mpg123")
        except Exception as e:
            logger.error(f"mpg123 playback error: {e}")
        finally:
            try:
                Path(temp_path).unlink()
            except Exception:
                pass

    # ─── Stats ────────────────────────────────────────────────────────

    def get_stats(self) -> dict[str, Any]:
        """Get TTS statistics.

        Returns:
            Dict with stats.
        """
        return {
            "enabled": self.config.enabled,
            "provider": self.config.provider,
            "voice": self.config.voice,
            "mock_mode": self._mock_mode,
            "speak_count": self._speak_count,
            "is_speaking": self._is_speaking,
        }
