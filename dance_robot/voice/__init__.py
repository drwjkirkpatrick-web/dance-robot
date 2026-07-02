# dance_robot.voice — Speech-to-text and text-to-speech
#
# This package handles voice input and output for the dance robot:
#   1. stt.py — Speech-to-text (faster-whisper local, Groq/OpenAI fallback)
#   2. tts.py — Text-to-speech (Edge TTS default, OpenAI/ElevenLabs fallback)
#
# Architecture:
#   Microphone → STT → transcript → IntentParser → Cortex → decision
#                                                          │
#   Speaker ← TTS ← speech_text ←────────────────────────┘
#
# Both modules use mock-safe patterns for development without hardware.
#
# Reference: Weaver at /home/walker/projects/weaver/weaver/voice/ for patterns.

from __future__ import annotations

try:
    from dance_robot.voice.stt import SpeechToText, STTConfig
    _HAS_STT = True
except ImportError:
    _HAS_STT = False

try:
    from dance_robot.voice.tts import TextToSpeech, TTSConfig
    _HAS_TTS = True
except ImportError:
    _HAS_TTS = False

__all__ = [
    "SpeechToText",
    "STTConfig",
    "TextToSpeech",
    "TTSConfig",
]
