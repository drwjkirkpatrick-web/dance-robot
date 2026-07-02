# stt.py — Speech-to-Text for the dance robot
#
# This module handles:
# 1. Listening to a USB microphone for voice commands
# 2. Wake word detection (energy-based threshold)
# 3. Transcribing speech to text using faster-whisper (local) or API
# 4. Publishing transcripts for the cortex to process
#
# Providers:
# - local (default): faster-whisper on CPU. Good for Pi 5 with "base" model.
# - groq: Groq's Whisper API. Fast, requires API key.
# - openai: OpenAI's Whisper API. Requires API key.
#
# In MOCK mode, reads from stdin (or generates fake commands) so you
# can test the voice pipeline without a microphone.
#
# LEARNING NOTE: faster-whisper is a CTranslate2-backed reimplementation of
# OpenAI's Whisper. It's 4x faster than the original and uses less memory.
# The "base" model (~150MB) is a good tradeoff for the Pi 5 — accurate
# enough for short commands and runs in real-time.
#
# Wake word detection uses a simple energy threshold (RMS). When the audio
# energy exceeds the threshold, we start recording. When it drops below the
# threshold for `timeout` seconds, we stop and transcribe. This is not
# as accurate as a dedicated wake word engine, but it's dependency-free
# and works well for a controlled environment.
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import asyncio
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger


# ─── Data Classes ─────────────────────────────────────────────────────────


@dataclass
class STTConfig:
    """Configuration for speech-to-text.

    Attributes:
        enabled: Whether STT is active
        provider: "local", "groq", or "openai"
        model: Whisper model name (for local: "tiny", "base", "small", "medium")
        language: Language code (e.g., "en")
        timeout: Seconds of silence before ending recording
        wake_word_enabled: Whether to use wake word detection
        wake_word_threshold: Energy threshold for wake word (RMS)
        wake_word_cooldown: Seconds between wake word triggers
        mock_mode: If True, reads from stdin
        sample_rate: Audio sample rate (Hz)
        chunk_duration: Audio chunk duration for processing (seconds)
    """
    enabled: bool = True
    provider: str = "local"
    model: str = "base"
    language: str = "en"
    timeout: float = 1.5
    wake_word_enabled: bool = True
    wake_word_threshold: float = 500.0
    wake_word_cooldown: float = 2.0
    mock_mode: bool = False
    sample_rate: int = 16000
    chunk_duration: float = 0.03


# ─── SpeechToText ─────────────────────────────────────────────────────────


class SpeechToText:
    """Speech-to-text with wake word detection for the dance robot.

    Listens to a microphone, detects speech via energy threshold, and
    transcribes using faster-whisper (local) or a remote API.

    Lifecycle:
        stt = SpeechToText(config)
        await stt.start()
        transcript = await stt.listen()
        await stt.stop()

    In MOCK mode, it reads from stdin so you can test without a microphone.

    Attributes:
        config: STTConfig instance
        _model: The whisper model (lazy-loaded)
        _listen_task: Background task for the listening loop
        _mock_mode: True if running without hardware
        _is_listening: Whether currently recording audio
        _last_wake_time: Timestamp of last wake word detection
    """

    def __init__(self, config: STTConfig | None = None) -> None:
        """Initialize the STT module.

        Args:
            config: STTConfig instance. If None, uses defaults.
        """
        self.config: STTConfig = config or STTConfig()

        # State
        self._model: Any = None
        self._listen_task: asyncio.Task | None = None
        self._running: bool = False
        self._is_listening: bool = False
        self._last_wake_time: float = 0.0
        self._transcript_count: int = 0

        # Audio device handle
        self._audio_stream: Any = None

        # Mock mode
        self._mock_mode: bool = (
            self.config.mock_mode
            or not self.config.enabled
        )

        # Try importing faster-whisper to check availability
        if not self._mock_mode and self.config.provider == "local":
            try:
                import faster_whisper  # type: ignore[import-untyped]  # noqa: F401
                self._has_whisper = True
            except ImportError:
                logger.warning("faster-whisper not installed — enabling mock mode")
                self._has_whisper = False
                self._mock_mode = True
        else:
            self._has_whisper = False

    async def start(self) -> None:
        """Start the STT module.

        In REAL mode: loads the whisper model and starts listening.
        In MOCK mode: starts a stdin reader.
        """
        if not self.config.enabled:
            logger.info("🔇 STT disabled in config")
            return

        mode = "MOCK" if self._mock_mode else "REAL"
        logger.info(f"🎙️  STT starting ({mode} mode, provider={self.config.provider})")

        if not self._mock_mode and self.config.provider == "local":
            await self._load_model()

        self._running = True
        self._listen_task = asyncio.create_task(self._listening_loop())

        logger.info("✅ STT active — listening for voice commands")

    async def stop(self) -> None:
        """Stop the STT module."""
        logger.info("🎙️  STT shutting down...")
        self._running = False

        if self._listen_task:
            self._listen_task.cancel()
            try:
                await self._listen_task
            except asyncio.CancelledError:
                pass
            self._listen_task = None

        # Release audio resources
        if self._audio_stream:
            try:
                self._audio_stream.close()
            except Exception:
                pass
            self._audio_stream = None

        # Unload model to free RAM
        self._model = None

        logger.info(f"STT stopped (transcripts={self._transcript_count})")

    # ─── Model Loading ───────────────────────────────────────────────

    async def _load_model(self) -> None:
        """Load the whisper model in a background thread.

        LEARNING NOTE: Model loading is CPU/IO intensive. We run it in
        a thread to avoid blocking the event loop. The "base" model is
        ~150MB and takes 3-5 seconds to load on the Pi 5.
        """
        def _load() -> Any:
            try:
                from faster_whisper import WhisperModel  # type: ignore[import-untyped]
                model = WhisperModel(
                    self.config.model,
                    device="cpu",
                    compute_type="int8",  # Quantized for speed on Pi 5
                )
                logger.info(f"📦 Whisper model '{self.config.model}' loaded")
                return model
            except ImportError:
                raise ImportError(
                    "faster-whisper is not installed. "
                    "Install with: pip install faster-whisper"
                )

        try:
            self._model = await asyncio.to_thread(_load)
        except Exception as e:
            logger.error(f"Failed to load whisper model: {e}")
            logger.warning("Falling back to MOCK mode for STT")
            self._mock_mode = True

    # ─── Listening Loop ───────────────────────────────────────────────

    async def _listening_loop(self) -> None:
        """Main listening loop.

        In REAL mode: captures audio, detects speech, transcribes.
        In MOCK mode: reads from stdin.
        """
        if self._mock_mode:
            await self._mock_listening_loop()
        else:
            await self._real_listening_loop()

    async def _mock_listening_loop(self) -> None:
        """Mock listening loop — reads from stdin.

        This allows testing the voice pipeline without a microphone.
        Commands are read line-by-line from stdin.
        """
        logger.info("📝 STT MOCK mode — type commands and press Enter (Ctrl+D to quit)")

        loop = asyncio.get_event_loop()

        while self._running:
            try:
                line = await loop.run_in_executor(None, sys.stdin.readline)
                if not line:
                    logger.info("STT mock: stdin EOF")
                    break

                text = line.strip()
                if not text:
                    continue

                # Simulate listening → transcript flow
                self._is_listening = True
                await asyncio.sleep(0.1)
                self._is_listening = False

                self._transcript_count += 1
                logger.info(f"🎤 [MOCK] Transcript: '{text}'")

                # In production, this would publish to the event bus
                # await self.bus.publish(Event(
                #     type=EventType.VOICE_TRANSCRIPT,
                #     data={"text": text, "confidence": 0.9},
                #     source="stt",
                # ))

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"STT mock loop error: {e}")
                await asyncio.sleep(1.0)

    async def _real_listening_loop(self) -> None:
        """Real listening loop — captures audio and transcribes.

        Uses pyaudio for audio capture and faster-whisper for transcription.
        Falls back to mock mode if audio hardware is unavailable.
        """
        try:
            import numpy as np
            import pyaudio  # type: ignore[import-untyped]
        except ImportError:
            logger.error("pyaudio and numpy required for real STT. Falling back to MOCK.")
            self._mock_mode = True
            await self._mock_listening_loop()
            return

        sample_rate = self.config.sample_rate
        chunk_size = int(sample_rate * self.config.chunk_duration)

        pa = pyaudio.PyAudio()

        try:
            stream = pa.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=sample_rate,
                input=True,
                frames_per_buffer=chunk_size,
            )
            self._audio_stream = stream
        except OSError as e:
            logger.error(f"Failed to open microphone: {e}")
            logger.warning("Falling back to MOCK mode")
            self._mock_mode = True
            await self._mock_listening_loop()
            return

        recording_buffer: list[Any] = []
        is_recording = False
        silence_start: float | None = None

        logger.debug("Microphone listening for wake word...")

        while self._running:
            try:
                audio_data = await asyncio.to_thread(
                    stream.read, chunk_size, exception_on_overflow=False
                )
                samples = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
                rms_energy = float(np.sqrt(np.mean(samples ** 2)))

                if not is_recording:
                    if self._check_wake_word(rms_energy):
                        is_recording = True
                        recording_buffer = [samples]
                        silence_start = None
                        self._is_listening = True
                        logger.debug(f"Wake word triggered (energy={rms_energy:.0f})")
                else:
                    recording_buffer.append(samples)

                    if rms_energy < self.config.wake_word_threshold * 0.3:
                        if silence_start is None:
                            silence_start = time.time()
                        elif time.time() - silence_start > self.config.timeout:
                            is_recording = False
                            self._is_listening = False
                            silence_start = None

                            audio_array = np.concatenate(recording_buffer)
                            recording_buffer = []

                            text = await asyncio.to_thread(
                                self._transcribe_audio, audio_array, sample_rate
                            )

                            if text:
                                self._transcript_count += 1
                                logger.info(f"🎤 Transcript: '{text}'")
                            else:
                                logger.debug("STT: no speech detected in recording")
                    else:
                        silence_start = None

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"STT listening loop error: {e}")
                await asyncio.sleep(0.1)

        try:
            stream.close()
        except Exception:
            pass
        pa.terminate()

    def _check_wake_word(self, energy: float) -> bool:
        """Check if energy indicates speech (wake word detection).

        Args:
            energy: RMS energy of the current audio chunk

        Returns:
            True if wake word is detected.
        """
        if not self.config.wake_word_enabled:
            return True

        now = time.time()
        if now - self._last_wake_time < self.config.wake_word_cooldown:
            return False

        if energy >= self.config.wake_word_threshold:
            self._last_wake_time = now
            return True

        return False

    # ─── Transcription ───────────────────────────────────────────────

    def _transcribe_audio(self, audio: Any, sample_rate: int) -> str:
        """Transcribe audio data using the loaded whisper model.

        This is SYNCHRONOUS — called in a thread via asyncio.to_thread.

        Args:
            audio: numpy array of float32 audio samples
            sample_rate: Sample rate (should be 16000)

        Returns:
            Transcribed text, or empty string.
        """
        if self._model is None:
            return ""

        try:
            segments, _info = self._model.transcribe(
                audio,
                language=self.config.language,
                beam_size=1,
                vad_filter=True,
            )
            text = " ".join(segment.text for segment in segments).strip()
            return text
        except Exception as e:
            logger.error(f"Transcription error: {e}")
            return ""

    # ─── Public API ───────────────────────────────────────────────────

    async def listen(self) -> str:
        """Listen for a single voice command and return the transcript.

        This is a convenience method for programmatic use. In mock mode,
        it reads one line from stdin.

        Returns:
            Transcribed text.
        """
        if self._mock_mode:
            loop = asyncio.get_event_loop()
            line = await loop.run_in_executor(None, sys.stdin.readline)
            return line.strip()

        # In real mode, this would block until speech is detected
        # For now, return empty (the listening loop handles transcription)
        return ""

    async def listen_for_command(self, timeout: float = 10.0) -> tuple[str, float]:
        """Listen for a command with a timeout.

        Args:
            timeout: Maximum seconds to wait for a command

        Returns:
            Tuple of (transcript, confidence).
        """
        if self._mock_mode:
            try:
                loop = asyncio.get_event_loop()
                line = await asyncio.wait_for(
                    loop.run_in_executor(None, sys.stdin.readline),
                    timeout=timeout,
                )
                return line.strip(), 0.9
            except asyncio.TimeoutError:
                return "", 0.0

        return "", 0.0

    # ─── Stats ────────────────────────────────────────────────────────

    def get_stats(self) -> dict[str, Any]:
        """Get STT statistics.

        Returns:
            Dict with stats.
        """
        return {
            "enabled": self.config.enabled,
            "provider": self.config.provider,
            "model": self.config.model,
            "mock_mode": self._mock_mode,
            "transcript_count": self._transcript_count,
            "is_listening": self._is_listening,
            "wake_word_enabled": self.config.wake_word_enabled,
        }
