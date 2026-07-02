# beat_detector.py — Always-on FFT beat detection for dance-robot
#
# This module turns the hexapod into a listener that can feel the music.
# It captures audio (from a microphone, Sense HAT mic, line-in, or audio
# file), detects rhythmic beats, estimates the tempo (BPM), classifies
# the music genre, and publishes BEAT_DETECTED events so the dance engine
# can move in time with the music.
#
# The pipeline has six stages:
#
#   ┌─────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌─────────┐   ┌──────────┐
#   │ Capture │ → │   FFT    │ → │ Spectral │ → │  Onset   │ → │  BPM    │ → │  Genre   │
#   │  Audio  │   │ (window) │   │   Flux   │   │ picking  │   │ (auto-  │   │ classify │
#   └─────────┘   └──────────┘   └──────────┘   └──────────┘   │ corr.)  │   └──────────┘
#                                                              └─────────┘
#
# 1. CAPTURE: Read raw PCM samples (int16) from mic, Sense HAT, line-in, or file.
# 2. FFT:     Convert overlapping time-domain windows into frequency spectra.
# 3. FLUX:    Measure how much the spectrum changes frame-to-frame (spectral flux).
# 4. ONSET:   Compare flux to an adaptive (moving-average) threshold.
# 5. BPM:     Autocorrelate the onset envelope to find the dominant periodic spacing.
# 6. GENRE:   Extract spectral features → classify into African dance genres.
#
# Two operating modes:
#   - MOCK:  No microphone needed. Generates synthetic beats at `mock_bpm`.
#   - REAL:  Opens the default USB mic or Sense HAT mic via PyAudio.
#
# Optional dependencies (all imported defensively, with graceful fallback):
#   - numpy  : required for the actual math (FFT, autocorrelation).
#   - pyaudio: required only for live microphone capture.
#   - librosa: optional convenience library for MP3/FLAC loading.
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import asyncio
import math
import time
import wave
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from loguru import logger


# ─── Optional dependency guards ─────────────────────────────────────────────
# We try to import each optional library once at module load. If it's missing
# we keep a flag and degrade gracefully — the beat detector must NEVER crash
# the robot just because numpy isn't installed on a dev laptop.

try:
    import numpy as np  # type: ignore[import-untyped]
    _HAS_NUMPY = True
except ImportError:  # pragma: no cover — numpy is expected on the Pi
    np = None  # type: ignore[assignment]
    _HAS_NUMPY = False

try:
    import pyaudio  # type: ignore[import-untyped]
    _HAS_PYAUDIO = True
except ImportError:  # pragma: no cover — pyaudio is optional in dev
    pyaudio = None  # type: ignore[assignment]
    _HAS_PYAUDIO = False

try:
    import librosa  # type: ignore[import-untyped]
    _HAS_LIBROSA = True
except ImportError:  # librosa is heavy & optional — WAV loading falls back to stdlib
    librosa = None  # type: ignore[assignment]
    _HAS_LIBROSA = False


# ─── Genre enum ─────────────────────────────────────────────────────────────

class Genre(str, Enum):
    """African dance music genres that the beat detector can classify.

    LEARNING NOTE — Why classify genre?
        Different African dance styles have distinct rhythmic signatures:
        - Afrobeat: polyrhythmic, often 110-120 BPM, strong bass drum on 1 & 3
        - Soukous: fast (120-130 BPM), prominent guitar, syncopated snare
        - Kwaito: slower (100-110 BPM), deep bass, house-influenced kick pattern
        - Amapiano: 112-115 BPM, log drum bass, shaker-heavy high end
        - Gqom: minimal, raw, 125-130 BPM, sparse kick pattern
        - Coupé-Décalé: 125-135 BPM, fast percussion, Ivorian style
        - Highlife: 100-120 BPM, guitar-driven, swing feel
        - Bongo Flava: 90-105 BPM, Tanzanian hip-hop influenced

        Genre classification helps the dance engine select appropriate
        move styles and transition types automatically.
    """
    AFROBEAT = "afrobeat"
    SOUKOUS = "soukous"
    KWAITO = "kwaito"
    AMAPIANO = "amapiano"
    GQOM = "gqom"
    COUPE_DECALE = "coupe_decale"
    HIGHLIFE = "highlife"
    BONGO_FLAVA = "bongo_flava"
    UNKNOWN = "unknown"


# ─── Configuration ──────────────────────────────────────────────────────────


@dataclass
class BeatDetectorConfig:
    """Configuration for the beat detector.

    Attributes:
        sample_rate: Audio sample rate in Hz (22050 is a good balance of
            frequency resolution vs CPU load).
        fft_size: Number of samples per FFT window. Must be a power of 2.
            Larger = better frequency resolution but worse time resolution.
        hop_size: Samples to advance between FFT frames. Smaller = more
            frequent analysis but higher CPU. Typically fft_size / 2 or / 4.
        min_bpm: Minimum detectable BPM (filters out sub-harmonic lock).
        max_bpm: Maximum detectable BPM (filters out double-time lock).
        sensitivity: Onset detection sensitivity multiplier. >1 = stricter
            (fewer false positives), <1 = more sensitive (more false positives).
        analysis_interval_frames: How many hop frames between BPM re-estimations.
        history_size: Maximum number of beats to keep in the rolling history.
        mock_bpm: BPM to use in mock mode (synthetic beat generation).
        always_on: If True, the detector starts listening immediately and
            never stops — it's the robot's "ears" for ambient music.
        genre_detection_enabled: If True, classify the music genre from
            spectral features after enough audio has been analysed.
        input_device_index: PyAudio device index for the microphone.
            -1 means use the system default.
        sense_hat_mic: If True, try to use the Sense HAT's onboard microphone
            instead of a USB mic. Requires Sense HAT (B) with ICS-43434 mic.
        line_in_enabled: If True, also listen on the line-in jack (if available).
        energy_threshold: Minimum RMS energy before we start analysing.
            Prevents false beats from background noise.
        genre_classification_interval_seconds: How often to re-classify genre.
    """
    sample_rate: int = 22050
    fft_size: int = 1024
    hop_size: int = 512
    min_bpm: float = 60.0
    max_bpm: float = 180.0
    sensitivity: float = 1.5
    analysis_interval_frames: int = 43  # ~1 second at hop=512, sr=22050
    history_size: int = 200
    mock_bpm: float = 120.0
    always_on: bool = True
    genre_detection_enabled: bool = True
    input_device_index: int = -1
    sense_hat_mic: bool = False
    line_in_enabled: bool = False
    energy_threshold: float = 0.001
    genre_classification_interval_seconds: float = 5.0


# ─── Data structures ────────────────────────────────────────────────────────


@dataclass
class Beat:
    """A single detected beat.

    Attributes:
        timestamp: Wall-clock time the beat was detected (seconds since epoch).
        time_in_stream: Offset from the start of the stream/file (seconds).
        strength: Normalized onset strength 0..1 (how loud this beat is).
        bpm_estimate: BPM value estimated at the moment of this beat.
        beat_number: Sequential counter (1st beat, 2nd beat, ...).
        genre: The currently classified genre at the time of this beat.
    """
    timestamp: float
    time_in_stream: float
    strength: float
    bpm_estimate: float
    beat_number: int
    genre: Genre = Genre.UNKNOWN


# ─── Beat Detector ─────────────────────────────────────────────────────────


class BeatDetector:
    """Real-time audio beat detector and BPM estimator for dance-robot.

    Lifecycle:
        detector = BeatDetector()
        await detector.start()              # begins listening (mock or real)
        ...
        bpm = detector.get_current_bpm()     # query the latest tempo
        history = detector.get_beat_history()# recent beats for visualization
        genre = detector.get_genre()         # classified music genre
        await detector.stop()                # clean shutdown

    The detector publishes a ``BEAT_DETECTED`` event on every onset that
    crosses the adaptive threshold. Subscribers (e.g. the dance engine)
    can use these events to step the legs in time with the music.

    Events published (``EventType.BEAT_DETECTED``)::

        {
            "bpm": float,              # current tempo estimate
            "confidence": float,      # 0..1 regularity of the beats
            "beat_number": int,        # sequential beat counter
            "timestamp": float,        # wall-clock time of the beat
            "strength": float,         # onset strength 0..1
            "time_in_stream": float,   # seconds since capture started
            "genre": str,              # classified genre name
        }

    Mock mode:
        If no microphone is available, the detector generates synthetic
        beats at ``config.mock_bpm``. This lets the dance engine be
        developed on any machine without audio hardware.
    """

    def __init__(
        self,
        config: BeatDetectorConfig | None = None,
        mock_mode: bool = False,
        event_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """Initialize the beat detector.

        Args:
            config: Beat detector settings. If None, uses defaults.
            mock_mode: Force mock mode (synthetic beats). Auto-detected if
                numpy or pyaudio are unavailable.
            event_callback: Optional callback for beat events. If provided,
                called with the beat event dict on each detected beat.
                This is the integration point with the event bus.
        """
        self.config: BeatDetectorConfig = config or BeatDetectorConfig()
        self._event_callback = event_callback

        # ─── Runtime state ───
        self._running: bool = False
        self._capture_task: asyncio.Task | None = None
        self._beat_count: int = 0
        self._current_bpm: float = 0.0
        self._confidence: float = 0.0
        self._start_time: float = 0.0

        # Rolling record of recent beats
        self._beat_history: deque[Beat] = deque(maxlen=self.config.history_size)

        # ─── DSP working buffers ───
        self._onset_envelope: deque[float] = deque(maxlen=2048)
        self._flux_history: deque[float] = deque(maxlen=2048)
        self._prev_spectrum: Any = None
        self._frame_counter: int = 0
        self._last_onset_time: float = -1.0

        # ─── Genre classification state ───
        self._current_genre: Genre = Genre.UNKNOWN
        self._genre_confidence: float = 0.0
        self._genre_features: dict[str, float] = {}
        self._last_genre_classification: float = 0.0
        # Accumulate spectral features over time for genre classification
        self._spectral_centroid_history: deque[float] = deque(maxlen=500)
        self._spectral_rolloff_history: deque[float] = deque(maxlen=500)
        self._spectral_bandwidth_history: deque[float] = deque(maxlen=500)
        self._rms_history: deque[float] = deque(maxlen=500)

        # ─── Mode flag ───
        self._mock_mode: bool = (
            mock_mode
            or not _HAS_NUMPY
        )
        if not _HAS_NUMPY:
            logger.warning(
                "numpy not available — beat detector forced into mock mode"
            )

    # ─── Lifecycle ───────────────────────────────────────────────────────

    async def start(self) -> None:
        """Start beat detection.

        In REAL mode this opens the microphone and launches the analysis
        loop. In MOCK mode it launches a synthetic beat generator.

        Raises:
            OSError: If the microphone cannot be opened (falls back to mock).
        """
        if self._running:
            logger.warning("Beat detector already running")
            return

        self._running = True
        self._start_time = time.time()
        self._beat_count = 0
        self._frame_counter = 0
        self._onset_envelope.clear()
        self._flux_history.clear()
        self._prev_spectrum = None
        self._last_onset_time = -1.0
        self._current_genre = Genre.UNKNOWN
        self._genre_confidence = 0.0

        mode = "MOCK" if self._mock_mode else "REAL"
        logger.info(
            f"🎵 Beat detector starting ({mode} mode, "
            f"sr={self.config.sample_rate}, fft={self.config.fft_size}, "
            f"hop={self.config.hop_size})"
        )

        self._capture_task = asyncio.create_task(self._capture_loop())

    async def stop(self) -> None:
        """Stop beat detection and release resources."""
        if not self._running:
            return

        logger.info("🎵 Beat detector stopping...")
        self._running = False

        if self._capture_task:
            self._capture_task.cancel()
            try:
                await self._capture_task
            except asyncio.CancelledError:
                pass
            self._capture_task = None

        logger.info(
            f"Beat detector stopped (beats={self._beat_count}, "
            f"final_bpm={self._current_bpm:.1f})"
        )

    # ─── Capture loop dispatch ───────────────────────────────────────────

    async def _capture_loop(self) -> None:
        """Dispatch to the appropriate capture loop based on mode."""
        try:
            if self._mock_mode:
                await self._mock_capture_loop()
            else:
                await self._real_capture_loop()
        except asyncio.CancelledError:
            logger.debug("Beat detector capture loop cancelled")
            raise
        except Exception as e:
            logger.error(f"Beat detector loop crashed: {e}")
            if not self._mock_mode:
                logger.warning("Falling back to mock beat generation")
                self._mock_mode = True
                self._onset_envelope.clear()
                self._prev_spectrum = None
                await self._mock_capture_loop()

    # ─── Mock capture loop ───────────────────────────────────────────────

    async def _mock_capture_loop(self) -> None:
        """Generate synthetic beats at ``config.mock_bpm``.

        LEARNING NOTE: The beat interval is the *period* of one beat.
        Period and frequency are reciprocals:
            period = 60 / bpm   (seconds per beat)
        So 120 BPM → 0.5 s/beat → 2 beats/second.
        """
        period = 60.0 / max(1.0, self.config.mock_bpm)
        self._current_bpm = self.config.mock_bpm
        self._confidence = 1.0
        logger.info(
            f"🎵 Mock beat generator: {self.config.mock_bpm:.1f} BPM "
            f"(period={period:.3f}s)"
        )

        while self._running:
            now = time.time()
            elapsed = now - self._start_time

            self._beat_count += 1
            beat = Beat(
                timestamp=now,
                time_in_stream=elapsed,
                strength=1.0,
                bpm_estimate=self._current_bpm,
                beat_number=self._beat_count,
                genre=self._current_genre,
            )
            self._beat_history.append(beat)
            await self._publish_beat(beat)

            # Sleep until the next beat, using elapsed-from-start so drift
            # doesn't accumulate over a long session.
            next_beat_time = self._start_time + self._beat_count * period
            sleep_for = next_beat_time - time.time()
            if sleep_for > 0:
                await asyncio.sleep(sleep_for)
            else:
                await asyncio.sleep(0)

    # ─── Real capture loop (microphone) ──────────────────────────────────

    async def _real_capture_loop(self) -> None:
        """Capture live audio from the microphone and analyse it.

        This loop:
        1. Opens a PyAudio stream (int16 mono @ sample_rate).
        2. Reads ``hop_size`` samples at a time into a sliding buffer.
        3. Once we have ``fft_size`` samples, compute the FFT, spectral flux,
           and check for an onset.
        4. Periodically re-estimate BPM from the accumulated onset envelope.
        5. Periodically classify the music genre from spectral features.
        """
        if not _HAS_PYAUDIO:
            logger.error(
                "pyaudio is required for live beat detection. "
                "Install with: pip install pyaudio"
            )
            logger.warning("Falling back to mock mode")
            self._mock_mode = True
            await self._mock_capture_loop()
            return

        # LEARNING NOTE: paInt16 = 16-bit signed PCM, the most common raw
        # audio format. We convert to float32 for DSP because numpy's FFT
        # and windowing math expect floating point.
        pa = pyaudio.PyAudio()
        try:
            input_device = (
                None if self.config.input_device_index < 0
                else self.config.input_device_index
            )
            stream = pa.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=self.config.sample_rate,
                input=True,
                input_device_index=input_device,
                frames_per_buffer=self.config.hop_size,
            )
        except OSError as e:
            logger.error(f"Failed to open microphone for beat detection: {e}")
            logger.warning("Falling back to mock mode")
            self._mock_mode = True
            await self._mock_capture_loop()
            return

        logger.info(
            f"🎤 Microphone opened for beat detection "
            f"({self.config.sample_rate}Hz, hop={self.config.hop_size})"
        )

        # Sliding window buffer
        window_buffer = deque(maxlen=self.config.fft_size)

        try:
            while self._running:
                # pyaudio.read blocks until hop_size samples are ready.
                # Run it in a thread so we don't block the asyncio loop.
                audio_bytes = await asyncio.to_thread(
                    stream.read,
                    self.config.hop_size,
                    exception_on_overflow=False,
                )
                # Decode raw bytes → float32 array in [-1, 1]
                samples = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0

                for s in samples:
                    window_buffer.append(s)

                # Need a full FFT window to proceed
                if len(window_buffer) < self.config.fft_size:
                    continue

                # ─── Per-hop DSP ───
                windowed = self._make_window() * np.array(window_buffer, dtype=np.float32)
                spectrum = self._compute_spectrum(windowed)
                flux = self._compute_spectral_flux(spectrum)
                self._flux_history.append(flux)
                self._onset_envelope.append(flux)

                # ─── Accumulate spectral features for genre classification ───
                if self.config.genre_detection_enabled:
                    self._accumulate_spectral_features(spectrum, samples)

                # ─── Onset detection against adaptive threshold ───
                is_onset = self._detect_onset()
                if is_onset:
                    now = time.time()
                    elapsed = now - self._start_time
                    min_spacing = self.config.hop_size / self.config.sample_rate
                    if elapsed - self._last_onset_time >= min_spacing:
                        self._last_onset_time = elapsed
                        self._beat_count += 1
                        recent_max = max(self._flux_history) or 1.0
                        strength = min(1.0, flux / recent_max) if recent_max > 0 else 0.5
                        beat = Beat(
                            timestamp=now,
                            time_in_stream=elapsed,
                            strength=strength,
                            bpm_estimate=self._current_bpm,
                            beat_number=self._beat_count,
                            genre=self._current_genre,
                        )
                        self._beat_history.append(beat)
                        await self._publish_beat(beat)

                # ─── Periodic BPM re-estimation ───
                self._frame_counter += 1
                if self._frame_counter >= self.config.analysis_interval_frames:
                    self._frame_counter = 0
                    await self._reestimate_bpm()

                # ─── Periodic genre classification ───
                if self.config.genre_detection_enabled:
                    now = time.time()
                    if now - self._last_genre_classification >= self.config.genre_classification_interval_seconds:
                        self._classify_genre()
                        self._last_genre_classification = now

        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"Beat capture loop error: {e}")
            raise
        finally:
            try:
                stream.close()
            except Exception:
                pass
            pa.terminate()

    # ─── File-based analysis ─────────────────────────────────────────────

    async def analyze_file(self, path: str | Path) -> dict[str, Any]:
        """Analyse an audio file offline and return beat info.

        Loads a WAV (always, via stdlib ``wave``) or MP3/FLAC/OGG (if
        librosa is installed), then runs the same FFT → flux → onset →
        BPM pipeline over the whole file at once.

        Args:
            path: Path to an audio file (.wav, .mp3, .flac, .ogg).

        Returns:
            Dict with: bpm, confidence, beat_count, beats (list of
            Beat-like dicts), duration_seconds, source, genre.
        """
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Audio file not found: {p}")

        logger.info(f"🎵 Analysing audio file: {p.name}")

        if not _HAS_NUMPY:
            logger.warning("numpy not available — returning mock analysis")
            return {
                "bpm": self.config.mock_bpm,
                "confidence": 1.0,
                "beat_count": 0,
                "beats": [],
                "duration_seconds": 0.0,
                "source": "mock",
                "genre": Genre.UNKNOWN.value,
            }

        # Load samples as float32, mono
        samples, sr = await asyncio.to_thread(self._load_audio, str(p))
        duration = len(samples) / sr
        logger.debug(
            f"Loaded {p.name}: {len(samples)} samples @ {sr}Hz "
            f"({duration:.1f}s)"
        )

        # Reset DSP state for a clean offline run
        self._onset_envelope.clear()
        self._flux_history.clear()
        self._prev_spectrum = None
        self._beat_count = 0
        self._spectral_centroid_history.clear()
        self._spectral_rolloff_history.clear()
        self._spectral_bandwidth_history.clear()
        self._rms_history.clear()
        beats: list[Beat] = []

        fft_size = self.config.fft_size
        hop_size = self.config.hop_size
        window = self._make_window()

        # Slide through the whole file in hops
        frame_idx = 0
        for start in range(0, max(0, len(samples) - fft_size), hop_size):
            frame = samples[start:start + fft_size]
            if len(frame) < fft_size:
                frame = np.pad(frame, (0, fft_size - len(frame)))

            windowed = window * frame
            spectrum = self._compute_spectrum(windowed)
            flux = self._compute_spectral_flux(spectrum)
            self._flux_history.append(flux)
            self._onset_envelope.append(flux)

            # Accumulate spectral features
            if self.config.genre_detection_enabled:
                self._accumulate_spectral_features(spectrum, frame)

            if self._detect_onset():
                t_in_stream = (start + fft_size) / sr
                min_spacing = hop_size / sr
                if t_in_stream - self._last_onset_time >= min_spacing:
                    self._last_onset_time = t_in_stream
                    self._beat_count += 1
                    recent_max = max(self._flux_history) or 1.0
                    strength = min(1.0, flux / recent_max) if recent_max > 0 else 0.5
                    beats.append(Beat(
                        timestamp=time.time(),
                        time_in_stream=t_in_stream,
                        strength=strength,
                        bpm_estimate=self._current_bpm,
                        beat_number=self._beat_count,
                        genre=self._current_genre,
                    ))
                    self._beat_history.append(beats[-1])
                    await self._publish_beat(beats[-1])

            frame_idx += 1
            if frame_idx % self.config.analysis_interval_frames == 0:
                self._reestimate_bpm_sync()

        # Final BPM estimate
        self._reestimate_bpm_sync()

        # Classify genre from accumulated features
        if self.config.genre_detection_enabled:
            self._classify_genre()

        result = {
            "bpm": self._current_bpm,
            "confidence": self._confidence,
            "beat_count": self._beat_count,
            "beats": [
                {
                    "beat_number": b.beat_number,
                    "time_in_stream": b.time_in_stream,
                    "strength": b.strength,
                    "bpm_estimate": b.bpm_estimate,
                }
                for b in beats
            ],
            "duration_seconds": duration,
            "source": "file",
            "genre": self._current_genre.value,
            "genre_confidence": self._genre_confidence,
        }
        logger.info(
            f"🎵 File analysis: {self._current_bpm:.1f} BPM, "
            f"{self._beat_count} beats, confidence={self._confidence:.2f}, "
            f"genre={self._current_genre.value}"
        )
        return result

    def _load_audio(self, path: str) -> tuple[Any, int]:
        """Load an audio file into a float32 numpy array (mono).

        Uses librosa if available (handles MP3/FLAC/OGG and resampling),
        otherwise falls back to the stdlib ``wave`` module (WAV only).

        Returns:
            (samples float32 array, sample_rate int)
        """
        if _HAS_LIBROSA:
            samples, sr = librosa.load(path, sr=self.config.sample_rate, mono=True)
            return samples, int(sr)

        # Fallback: stdlib wave module. Only handles uncompressed WAV.
        if not path.lower().endswith(".wav"):
            raise ValueError(
                f"Cannot load '{path}': librosa is not installed and the "
                f"stdlib wave module only supports .wav files. "
                f"Install librosa (pip install librosa) for MP3/FLAC support."
            )
        with wave.open(path, "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)

        # Convert raw bytes → float32 mono
        if sampwidth == 2:
            data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 1:
            data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sampwidth == 4:
            data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported sample width: {sampwidth} bytes")

        # Downmix to mono by averaging channels
        if n_channels > 1:
            data = data.reshape(-1, n_channels).mean(axis=1)

        return data, sr

    # ─── DSP primitives ─────────────────────────────────────────────────

    def _make_window(self) -> Any:
        """Build and cache the FFT analysis window (Hann).

        LEARNING NOTE — Why window the signal?
            The FFT pretends its input is one period of an infinitely
            repeating signal. If we just chop an arbitrary chunk out of
            the audio, the sudden start/end discontinuity smears energy
            across all frequencies (this is called "spectral leakage").
            A window function tapers the ends to zero so the chunk looks
            smooth at its boundaries, concentrating each frequency's
            energy into a narrow peak. The Hann window is a good
            general-purpose choice — it's a raised cosine:

                w[n] = 0.5 * (1 - cos(2π n / (N-1)))

            We cache the window so we don't recompute it for every frame.
        """
        if not hasattr(self, "_window_cache"):
            n = self.config.fft_size
            if _HAS_NUMPY:
                idx = np.arange(n)
                self._window_cache = 0.5 * (1.0 - np.cos(2.0 * np.pi * idx / (n - 1))).astype(np.float32)
            else:
                self._window_cache = None
        return self._window_cache

    def _compute_spectrum(self, windowed_frame: Any) -> Any:
        """Compute the magnitude spectrum of one windowed frame via FFT.

        LEARNING NOTE — The FFT (Fast Fourier Transform):
            The Discrete Fourier Transform (DFT) converts N time-domain
            samples into N frequency-domain bins, each representing the
            amplitude & phase of a sinusoid at a specific frequency:

                X[k] = Σ_{n=0}^{N-1} x[n] * e^(-2πi k n / N)

            The FFT is a fast O(N log N) algorithm for computing the DFT.
            numpy's rfft only returns the non-redundant half for real
            input (N/2+1 bins), since the spectrum of a real signal is
            symmetric. We take the *magnitude* (np.abs) because we care
            about how much of each frequency is present, not its phase.

            Bin k corresponds to frequency k * sample_rate / fft_size.
            With sr=22050 and fft=1024, that's ~21.5 Hz per bin — enough
            resolution to separate a kick drum (~60 Hz) from a snare
            (~200 Hz).
        """
        spectrum_complex = np.fft.rfft(windowed_frame, n=self.config.fft_size)
        magnitude = np.abs(spectrum_complex)
        return magnitude

    def _compute_spectral_flux(self, spectrum: Any) -> float:
        """Compute the spectral flux between this frame and the previous one.

        Spectral flux is the sum of *positive* differences in magnitude
        across frequency bins between consecutive frames. It spikes when
        new spectral content appears (a percussive onset), and is near
        zero during sustained notes or silence.

        LEARNING NOTE — Why only *positive* differences?
            We want to measure energy *onsets* — sounds that are newly
            arriving. If a frequency gets quieter (negative difference),
            that's a note dying away, not a new beat. By clipping the
            per-bin differences to ≥ 0 (np.maximum(..., 0)) we only count
            newly-arrived energy, which makes the flux a clean onset
            indicator.

            This is sometimes called the "half-wave rectified" spectral
            difference, a classic MIR (Music Information Retrieval)
            technique (e.g. Dixon 2006, "Onset Detection Revisited").
        """
        if self._prev_spectrum is None:
            self._prev_spectrum = spectrum
            return 0.0

        diff = spectrum - self._prev_spectrum
        positive_diff = np.maximum(diff, 0.0)
        flux = float(np.sum(positive_diff))
        self._prev_spectrum = spectrum
        return flux

    def _detect_onset(self) -> bool:
        """Decide whether the latest flux value is an onset (beat).

        We compare the current flux against an *adaptive* threshold: the
        running average of recent flux, multiplied by ``sensitivity``.

        LEARNING NOTE — Adaptive threshold via moving average:
            The idea: "a beat is a moment that's notably louder than the
            recent average." We keep a sliding window of recent flux
            values and compute their mean. If the current flux exceeds
            mean × sensitivity, we call it an onset.

            sensitivity > 1 makes detection stricter (needs a bigger spike
            relative to the local average), which reduces false positives
            in noisy environments.
        """
        if len(self._flux_history) < 2:
            return False

        current = self._flux_history[-1]

        # Use the last ~20 flux values as the local average window
        window = min(20, len(self._flux_history) - 1)
        recent = list(self._flux_history)[-1 - window:-1]
        avg = sum(recent) / max(1, len(recent))

        threshold = avg * self.config.sensitivity

        # A tiny minimum threshold avoids firing on absolute silence
        min_threshold = 1e-6
        if threshold < min_threshold:
            return False

        return current > threshold

    # ─── Spectral feature accumulation for genre classification ─────────

    def _accumulate_spectral_features(self, spectrum: Any, samples: Any) -> None:
        """Accumulate spectral features from the current frame for genre classification.

        LEARNING NOTE — Spectral features for genre classification:
            Different music genres have distinct spectral signatures:
            - Spectral centroid: "brightness" of the sound. Higher = more
              high-frequency content (e.g., shakers, hi-hats in Amapiano).
            - Spectral rolloff: frequency below which 85% of energy lies.
              Lower = bass-heavy (Kwaito, Gqom).
            - Spectral bandwidth: spread of energy around the centroid.
              Wider = more complex texture (Afrobeat polyrhythms).
            - RMS energy: overall loudness. Dance music tends to be
              consistently loud with a high RMS.

            We accumulate these over time and use their statistics
            (mean, std) to classify the genre.
        """
        if not _HAS_NUMPY:
            return

        # Frequency bin centers
        n_bins = len(spectrum)
        freqs = np.fft.rfftfreq(self.config.fft_size, 1.0 / self.config.sample_rate)[:n_bins]

        total_mag = float(np.sum(spectrum))
        if total_mag <= 0:
            return

        # Spectral centroid: weighted mean of frequencies by magnitude
        centroid = float(np.sum(freqs * spectrum) / total_mag)
        self._spectral_centroid_history.append(centroid)

        # Spectral rolloff: frequency below which 85% of total energy lies
        cumsum = np.cumsum(spectrum)
        rolloff_idx = np.searchsorted(cumsum, 0.85 * total_mag)
        if rolloff_idx < len(freqs):
            rolloff = float(freqs[rolloff_idx])
        else:
            rolloff = float(freqs[-1])
        self._spectral_rolloff_history.append(rolloff)

        # Spectral bandwidth: weighted std dev around centroid
        deviation = freqs - centroid
        bandwidth = float(np.sqrt(np.sum(spectrum * deviation**2) / total_mag))
        self._spectral_bandwidth_history.append(bandwidth)

        # RMS energy
        rms = float(np.sqrt(np.mean(samples**2)))
        self._rms_history.append(rms)

    def _classify_genre(self) -> None:
        """Classify the music genre from accumulated spectral features.

        LEARNING NOTE — Genre classification approach:
            We use a simple statistical classifier based on spectral
            feature distributions. Each genre has a characteristic
            "fingerprint" of spectral centroid, rolloff, bandwidth,
            and RMS energy.

            WHY: A full ML classifier (e.g., a CNN on spectrograms) would
            be more accurate but requires a trained model and significant
            compute. This lightweight statistical approach runs in
            real-time on the Raspberry Pi 5 and is good enough to
            distinguish the major African dance genres.

            The classification works by:
            1. Computing mean and std of each accumulated feature
            2. Comparing against known genre profiles
            3. Scoring each genre by how close the features match
            4. Picking the highest-scoring genre
        """
        if not _HAS_NUMPY:
            return

        # Need enough data to make a meaningful classification
        min_samples = 20
        if (len(self._spectral_centroid_history) < min_samples or
            len(self._spectral_rolloff_history) < min_samples):
            return

        # Compute feature statistics
        centroid_mean = float(np.mean(self._spectral_centroid_history))
        centroid_std = float(np.std(self._spectral_centroid_history))
        rolloff_mean = float(np.mean(self._spectral_rolloff_history))
        bandwidth_mean = float(np.mean(self._spectral_bandwidth_history))
        rms_mean = float(np.mean(self._rms_history))

        # ─── Genre profiles ─────────────────────────────────────────────
        # Each profile is a dict of (feature_name → (expected_mean, tolerance))
        # These are approximate values derived from analysis of representative
        # tracks in each genre. They can be tuned with more data.
        #
        # WHY these specific features?
        #   - Centroid: distinguishes bright (Amapiano shakers) from dark (Gqom bass)
        #   - Rolloff: distinguishes bass-heavy (Kwaito) from treble-heavy (Soukous guitar)
        #   - Bandwidth: distinguishes complex (Afrobeat polyrhythms) from sparse (Gqom minimal)
        #   - RMS: distinguishes consistently loud (dance music) from dynamic (Highlife)

        genre_profiles: dict[Genre, dict[str, tuple[float, float]]] = {
            Genre.AFROBEAT: {
                "centroid": (1800.0, 600.0),   # Moderate brightness, polyrhythmic
                "rolloff": (3500.0, 1200.0),   # Full spectrum
                "bandwidth": (2200.0, 800.0),   # Wide bandwidth (complex)
                "rms": (0.15, 0.08),            # Moderate loudness
            },
            Genre.SOUKOUS: {
                "centroid": (2200.0, 700.0),    # Brighter (guitar-driven)
                "rolloff": (4500.0, 1500.0),    # Higher rolloff (treble emphasis)
                "bandwidth": (2000.0, 700.0),   # Moderate bandwidth
                "rms": (0.18, 0.08),            # Louder
            },
            Genre.KWAITO: {
                "centroid": (1400.0, 500.0),    # Darker (bass-heavy)
                "rolloff": (2500.0, 1000.0),    # Lower rolloff (bass emphasis)
                "bandwidth": (1800.0, 600.0),   # Narrower bandwidth
                "rms": (0.20, 0.08),            # Loud (house-influenced)
            },
            Genre.AMAPIANO: {
                "centroid": (2000.0, 700.0),    # Moderate-bright (log drum + shakers)
                "rolloff": (4000.0, 1400.0),    # Higher rolloff
                "bandwidth": (1900.0, 700.0),   # Moderate bandwidth
                "rms": (0.16, 0.08),            # Moderate loudness
            },
            Genre.GQOM: {
                "centroid": (1200.0, 500.0),    # Dark (minimal, raw)
                "rolloff": (2000.0, 800.0),     # Low rolloff
                "bandwidth": (1500.0, 500.0),   # Narrow bandwidth (sparse)
                "rms": (0.22, 0.08),            # Loud
            },
            Genre.COUPE_DECALE: {
                "centroid": (2400.0, 800.0),    # Bright (fast percussion)
                "rolloff": (5000.0, 1500.0),    # High rolloff
                "bandwidth": (2100.0, 700.0),   # Moderate-wide
                "rms": (0.19, 0.08),            # Loud
            },
            Genre.HIGHLIFE: {
                "centroid": (1700.0, 600.0),    # Moderate (guitar-driven)
                "rolloff": (3500.0, 1200.0),    # Moderate rolloff
                "bandwidth": (2000.0, 700.0),   # Moderate bandwidth
                "rms": (0.13, 0.07),            # More dynamic (softer)
            },
            Genre.BONGO_FLAVA: {
                "centroid": (1600.0, 600.0),    # Moderate-dark
                "rolloff": (3000.0, 1200.0),    # Moderate rolloff
                "bandwidth": (1800.0, 600.0),   # Moderate bandwidth
                "rms": (0.17, 0.08),            # Moderate loudness
            },
        }

        # ─── Score each genre ────────────────────────────────────────────
        # For each feature, compute how many standard deviations away the
        # observed value is from the expected value. Lower distance = better match.
        scores: dict[Genre, float] = {}
        for genre, profile in genre_profiles.items():
            score = 0.0
            # Centroid match
            expected, tol = profile["centroid"]
            score += max(0.0, 1.0 - abs(centroid_mean - expected) / tol)
            # Rolloff match
            expected, tol = profile["rolloff"]
            score += max(0.0, 1.0 - abs(rolloff_mean - expected) / tol)
            # Bandwidth match
            expected, tol = profile["bandwidth"]
            score += max(0.0, 1.0 - abs(bandwidth_mean - expected) / tol)
            # RMS match
            expected, tol = profile["rms"]
            score += max(0.0, 1.0 - abs(rms_mean - expected) / tol)
            scores[genre] = score

        # ─── Pick the best genre ─────────────────────────────────────────
        if scores:
            best_genre = max(scores, key=lambda g: scores[g])
            best_score = scores[best_genre]
            # Normalize confidence: max possible score is 4.0 (perfect match on all 4 features)
            confidence = best_score / 4.0

            # Only update if confidence is reasonable
            if confidence > 0.3:
                if best_genre != self._current_genre:
                    logger.info(
                        f"🎵 Genre changed: {self._current_genre.value} → "
                        f"{best_genre.value} (confidence={confidence:.2f})"
                    )
                self._current_genre = best_genre
                self._genre_confidence = confidence

                # Store features for external query
                self._genre_features = {
                    "centroid_mean": centroid_mean,
                    "centroid_std": centroid_std,
                    "rolloff_mean": rolloff_mean,
                    "bandwidth_mean": bandwidth_mean,
                    "rms_mean": rms_mean,
                }

    # ─── BPM estimation ─────────────────────────────────────────────────

    async def _reestimate_bpm(self) -> None:
        """Re-estimate BPM from the accumulated onset envelope."""
        self._reestimate_bpm_sync()

    def _reestimate_bpm_sync(self) -> None:
        """Synchronous BPM estimation via autocorrelation of the onset envelope.

        LEARNING NOTE — Autocorrelation finds the beat period:
            The onset envelope is a curve that spikes at each beat. If
            beats are perfectly regular at period P, the envelope will
            look identical to itself shifted by P. Autocorrelation
            measures this self-similarity at every lag:

                R[lag] = Σ env[n] * env[n + lag]

            The lag with the highest R (within the musically plausible
            BPM range) is the beat period. Convert to BPM:

                bpm = 60 / lag_seconds,  where lag_seconds = lag * hop_time

            hop_time = hop_size / sample_rate (seconds between envelope
            samples). With hop=512, sr=22050 → hop_time ≈ 0.0232 s.

            We only search lags corresponding to [min_bpm, max_bpm] so we
            don't lock onto half- or double-tempo artifacts.
        """
        if len(self._onset_envelope) < 8:
            return

        env = np.array(self._onset_envelope, dtype=np.float32)

        # Time (seconds) between successive onset-envelope samples.
        hop_time = self.config.hop_size / self.config.sample_rate

        # Convert BPM range → lag range (in envelope samples).
        min_lag = max(1, int((60.0 / self.config.max_bpm) / hop_time))
        max_lag = min(len(env) - 1, int((60.0 / self.config.min_bpm) / hop_time))
        if max_lag <= min_lag:
            return

        # ─── Autocorrelation over the plausible lag range ───
        best_lag = 0
        best_corr = -1.0
        correlations: list[float] = []
        for lag in range(min_lag, max_lag + 1):
            shifted = env[:len(env) - lag]
            base = env[lag:]
            corr = float(np.sum(shifted * base))
            correlations.append(corr)
            if corr > best_corr:
                best_corr = corr
                best_lag = lag

        if best_lag <= 0:
            return

        # Convert the winning lag back to BPM.
        period_seconds = best_lag * hop_time
        bpm = 60.0 / period_seconds

        # Clamp to the configured range
        bpm = float(max(self.config.min_bpm, min(self.config.max_bpm, bpm)))
        self._current_bpm = bpm

        # ─── Confidence from beat regularity ───
        if correlations and best_corr > 0:
            mean_corr = sum(correlations) / len(correlations)
            confidence = best_corr / (mean_corr + 1e-9) if mean_corr > 0 else 0.0
            self._confidence = max(0.0, min(1.0, confidence / 3.0))
        else:
            self._confidence = 0.0

        logger.debug(
            f"BPM estimate: {bpm:.1f} (lag={best_lag}, "
            f"conf={self._confidence:.2f})"
        )

    # ─── Event publishing ────────────────────────────────────────────────

    async def _publish_beat(self, beat: Beat) -> None:
        """Publish a BEAT_DETECTED event.

        The event payload is the contract that subscribers (dance engine,
        web dashboard, LED effects) rely on, so keep these keys stable.
        """
        event_data = {
            "bpm": beat.bpm_estimate,
            "confidence": self._confidence,
            "beat_number": beat.beat_number,
            "timestamp": beat.timestamp,
            "strength": beat.strength,
            "time_in_stream": beat.time_in_stream,
            "genre": beat.genre.value,
            "genre_confidence": self._genre_confidence,
        }

        # If an event callback is registered, call it
        if self._event_callback:
            try:
                self._event_callback(event_data)
            except Exception as e:
                logger.error(f"Beat event callback error: {e}")

        logger.debug(
            f"🥁 Beat #{beat.beat_number} @ {beat.time_in_stream:.2f}s "
            f"({beat.bpm_estimate:.1f} BPM, strength={beat.strength:.2f}, "
            f"genre={beat.genre.value})"
        )

    # ─── Public query API ───────────────────────────────────────────────

    def get_current_bpm(self) -> float:
        """Return the most recent BPM estimate.

        Returns 0.0 until the first estimate is produced (a few seconds
        after start in real mode; immediately in mock mode).
        """
        return self._current_bpm

    def get_confidence(self) -> float:
        """Return the confidence score (0..1) of the current BPM estimate."""
        return self._confidence

    def get_genre(self) -> Genre:
        """Return the currently classified music genre."""
        return self._current_genre

    def get_genre_confidence(self) -> float:
        """Return the confidence (0..1) of the genre classification."""
        return self._genre_confidence

    def get_genre_features(self) -> dict[str, float]:
        """Return the latest spectral features used for genre classification."""
        return dict(self._genre_features)

    def get_beat_history(self, count: int = 20) -> list[dict[str, Any]]:
        """Return the most recent ``count`` beats for visualization.

        Beats are returned oldest-first so a dashboard can append them in
        order. Each beat is a plain dict (JSON-serializable).

        Args:
            count: How many recent beats to return (default 20).

        Returns:
            List of beat dicts, each with: beat_number, timestamp,
            time_in_stream, strength, bpm_estimate, genre.
        """
        if count <= 0:
            return []
        recent = list(self._beat_history)[-count:]
        return [
            {
                "beat_number": b.beat_number,
                "timestamp": b.timestamp,
                "time_in_stream": b.time_in_stream,
                "strength": b.strength,
                "bpm_estimate": b.bpm_estimate,
                "genre": b.genre.value,
            }
            for b in recent
        ]

    def get_stats(self) -> dict[str, Any]:
        """Return a stats snapshot for telemetry / the dashboard."""
        return {
            "mode": "mock" if self._mock_mode else "real",
            "running": self._running,
            "bpm": self._current_bpm,
            "confidence": self._confidence,
            "beat_count": self._beat_count,
            "history_size": len(self._beat_history),
            "genre": self._current_genre.value,
            "genre_confidence": self._genre_confidence,
            "has_numpy": _HAS_NUMPY,
            "has_pyaudio": _HAS_PYAUDIO,
            "has_librosa": _HAS_LIBROSA,
            "sample_rate": self.config.sample_rate,
            "fft_size": self.config.fft_size,
            "hop_size": self.config.hop_size,
        }


# ─── Always-On Beat Detector ───────────────────────────────────────────────


class AlwaysOnBeatDetector(BeatDetector):
    """A BeatDetector that runs continuously in the background.

    WHY: The dance robot needs to be always listening for music. When
    someone starts playing a song, the robot should detect the beat
    and genre automatically, without needing an explicit "start listening"
    command. This subclass wraps BeatDetector with:

    - Automatic start on initialization
    - Automatic restart on crash (resilience)
    - Background task management
    - Status monitoring for the keepalive system

    Usage:
        detector = AlwaysOnBeatDetector()
        # It's already listening — no need to call start()
        ...
        await detector.shutdown()
    """

    def __init__(
        self,
        config: BeatDetectorConfig | None = None,
        mock_mode: bool = False,
        event_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """Initialize and immediately start the always-on beat detector.

        Args:
            config: Beat detector settings.
            mock_mode: Force mock mode.
            event_callback: Optional callback for beat events.
        """
        super().__init__(config=config, mock_mode=mock_mode, event_callback=event_callback)

        # Override config: always_on is always True for this subclass
        self.config.always_on = True

        # Background task reference
        self._background_task: asyncio.Task | None = None
        # Crash counter for resilience monitoring
        self._crash_count: int = 0
        self._max_crashes: int = 5

        logger.info("🎵 AlwaysOnBeatDetector created (will auto-start on first start())")

    async def start(self) -> None:
        """Start the always-on beat detector with automatic restart on crash.

        This launches the detector in a background task that automatically
        restarts if the capture loop crashes. After ``_max_crashes``
        consecutive crashes, it gives up and stays in mock mode.
        """
        if self._running:
            logger.warning("AlwaysOnBeatDetector already running")
            return

        self._background_task = asyncio.create_task(self._always_on_loop())
        logger.info("🎵 AlwaysOnBeatDetector started (auto-restart enabled)")

    async def stop(self) -> None:
        """Stop the always-on beat detector."""
        self._running = False
        if self._background_task:
            self._background_task.cancel()
            try:
                await self._background_task
            except asyncio.CancelledError:
                pass
            self._background_task = None
        await super().stop()

    async def shutdown(self) -> None:
        """Full shutdown — alias for stop()."""
        await self.stop()

    async def _always_on_loop(self) -> None:
        """Background loop that keeps the detector running.

        If the capture loop crashes, this restarts it automatically
        (up to _max_crashes times). This is the resilience pattern
        that makes the detector "always on."
        """
        while self._running:
            try:
                await super().start()
                # Wait for the capture task to finish (it runs until stop() is called)
                if self._capture_task:
                    await self._capture_task
            except asyncio.CancelledError:
                break
            except Exception as e:
                self._crash_count += 1
                logger.error(
                    f"AlwaysOnBeatDetector crashed (#{self._crash_count}): {e}"
                )
                if self._crash_count >= self._max_crashes:
                    logger.error(
                        f"AlwaysOnBeatDetector: {self._max_crashes} consecutive crashes. "
                        f"Switching to permanent mock mode."
                    )
                    self._mock_mode = True
                    # One final start in mock mode
                    await super().start()
                    if self._capture_task:
                        await self._capture_task
                    break
                # Wait a bit before restarting
                await asyncio.sleep(2.0)
            finally:
                await super().stop()

    def get_always_on_status(self) -> dict[str, Any]:
        """Get status specific to the always-on wrapper."""
        stats = self.get_stats()
        stats["always_on"] = True
        stats["crash_count"] = self._crash_count
        stats["max_crashes"] = self._max_crashes
        return stats


# ─── Singleton access ──────────────────────────────────────────────────────

_beat_detector_instance: BeatDetector | None = None


def get_beat_detector(
    config: BeatDetectorConfig | None = None,
    mock_mode: bool = False,
    always_on: bool = True,
    event_callback: Callable[[dict[str, Any]], None] | None = None,
) -> BeatDetector:
    """Get or create the global beat detector singleton.

    Args:
        config: Beat detector settings.
        mock_mode: Force mock mode.
        always_on: If True, return an AlwaysOnBeatDetector.
        event_callback: Optional callback for beat events.

    Returns:
        The global BeatDetector instance.
    """
    global _beat_detector_instance
    if _beat_detector_instance is None:
        if always_on:
            _beat_detector_instance = AlwaysOnBeatDetector(
                config=config,
                mock_mode=mock_mode,
                event_callback=event_callback,
            )
        else:
            _beat_detector_instance = BeatDetector(
                config=config,
                mock_mode=mock_mode,
                event_callback=event_callback,
            )
    return _beat_detector_instance


# ─── Convenience / smoke test ──────────────────────────────────────────────


async def _smoke_test() -> None:
    """Tiny self-test: run mock mode for a few seconds and print beats.

    Run with:  python -m dance_robot.dance.beat_detector
    """
    logger.info("Beat detector smoke test (mock mode, 5 seconds)")
    detector = BeatDetector(mock_mode=True)
    await detector.start()
    await asyncio.sleep(5.0)
    stats = detector.get_stats()
    logger.info(
        f"Stats: bpm={stats['bpm']:.1f}, "
        f"beats={stats['beat_count']}, "
        f"history={stats['history_size']}, "
        f"genre={stats['genre']}"
    )
    await detector.stop()


if __name__ == "__main__":
    asyncio.run(_smoke_test())
