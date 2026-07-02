# 🕺 Dance Robot

**AI-powered 18DOF hexapod dance robot** — learns African dances from YouTube, iteratively refines them, and curates a dance database.

Runs on **Raspberry Pi 5 (8GB)** with **Sense HAT (B)**, powered by onboard **Hermes Agent** with cloud LLM.

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Lines](https://img.shields.io/badge/lines-19K-orange.svg)](.)
[![Hardware](https://img.shields.io/badge/hardware-RPi%205%20%2B%20Sense%20HAT-red.svg)](.)

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        DANCE ROBOT BRAIN                            │
│                                                                     │
│  YouTube/Web ──→ DanceLearner ──→ PoseExtractor ──→ MoveMapper     │
│                                      │                              │
│  Sense HAT ──→ AlwaysOnBeat ──→ BeatDetector ──→ DanceEngine ──→ ServoDriver (18DOF)
│  (IMU+mic)      Detector          (FFT+BPM)        (routine exec)    │
│                                      │                              │
│  Microphone ──→ VoiceLearner ──→ IntentParser ──→ PhraseCache      │
│                                      │                              │
│  Hermes Agent ──→ Cortex (Cloud LLM) ──→ DecisionEngine            │
│  (onboard)         │                                                │
│                    └──→ IterationEngine ──→ DanceDB (SQLite)        │
│                         (expected vs actual)   (versioned, curated)  │
│                                                                     │
│  All modules ──→ EventBus ──→ SafetyGovernor ──→ Web Dashboard     │
│                  (async pub/sub)  (8 checks)      (FastAPI+WS)       │
└─────────────────────────────────────────────────────────────────────┘
```

## Features

### 🎵 Dance Learning
- **YouTube → Pose → Move pipeline**: Search, download, extract poses, map to 18DOF servo angles
- **8 African dance primitives**: Azonto, Gwara Gwara, Shaku Shaku, Alkayida, Zanku, Amapiano, Soukous, and more
- **36 pre-built moves** across 6 categories (Body, Legs, Arms, Poses, Combos, African)

### 🔄 Iterative Refinement
- **Expected vs Actual comparison**: Record planned angles, capture actual performance, compute delta
- **5 refinement strategies**: Angle correction, timing adjustment, transition smoothing, stability improvement, intensity scaling
- **Hermes learning protocol**: Cloud LLM analyzes delta and suggests refinements
- **Convergence tracking**: Auto-stop when delta < threshold

### 💾 Dance Database (SQLite)
- **Versioned storage**: Every iteration saved with full sensor data
- **Quality scoring**: Weighted composite (beat sync, smoothness, audience reaction, efficiency, novelty)
- **Auto-curation**: Top 20% promoted, bottom 10% archived
- **Search**: By genre, BPM, difficulty, creator

### 🎧 Always-On Beat Detection
- **FFT pipeline**: Spectral flux → onset detection → autocorrelation BPM
- **Genre classification**: 8 African music genres (Afrobeat, Soukous, Kwaito, Amapiano, etc.)
- **Multi-source**: Microphone, line-in, file analysis
- **Sense HAT mic integration**

### 🗣️ Voice Commands
- **Speech-to-text**: Local faster-whisper (default), Groq/OpenAI fallback
- **Text-to-speech**: Edge TTS (free, default), ElevenLabs/OpenAI fallback
- **Voice learning**: Collect examples → fine-tune Whisper → deploy improved model
- **Active learning**: Asks for clarification on unclear commands

### 💬 Phrase Cache
- **3-tier SQLite cache**: Intent match (<1ms) → Keyword (<5ms) → Fuzzy (<50ms)
- **500+ pre-seeded phrases** across 14 categories
- **Learning loop**: Saves novel LLM responses
- **Variety**: Excludes recently used phrases (anti-repetition)

### 🛡️ Safety
- **8 safety checks**: E-stop, battery, temperature, tilt, obstacle, human detection, speed cap, servo range
- **4 safety levels**: Child (30% speed), Adult (60%), Expert (80%), Disabled
- **Dance-specific**: Leg lift limits, body rotation speed, floor contact verification
- **Human proximity**: Auto-pause if person within 1m

### 🌐 Web Dashboard
- **FastAPI + WebSocket**: Live telemetry, sensor feed, dance state
- **REST API**: Start/stop dances, query library, trigger learning
- **Static dashboard**: Vanilla JS frontend

### 🔌 Hardware
- **18DOF servo control**: PCA9685 I2C driver, smooth interpolation, calibration offsets
- **Sense HAT (B)**: 9-DOF IMU, environmental sensors, 8×8 LED matrix, 5-button joystick
- **Inverse kinematics**: Body pose → 18 servo angles, gait generation (tripod/wave/ripple)
- **Mock-safe**: Every module works without hardware — develop anywhere

## Quick Start

```bash
# Clone
git clone https://github.com/drwjkirkpatrick-web/dance-robot.git
cd dance-robot

# Install (mock mode — no hardware needed)
pip install -e .

# Seed the phrase cache
python scripts/seed_phrases.py

# Run in mock mode
python -m dance_robot.main

# Run on Pi with real hardware
pip install -e ".[pi]"
DANCE_ROBOT_HARDWARE_MODE=real python -m dance_robot.main
```

## Project Structure

```
dance-robot/
├── dance_robot/           # Main package (29 files, ~19K lines)
│   ├── config.py          # Pydantic config (24 subsystem configs)
│   ├── event_bus.py       # Async pub/sub (50 event types)
│   ├── safety.py          # Safety governor (8 checks, 4 levels)
│   ├── keepalive.py       # Service keepalive manager
│   ├── main.py            # Orchestrator (startup/shutdown)
│   ├── hardware/          # Pi hardware layer
│   │   ├── servo_driver.py   # 18DOF PCA9685 control
│   │   ├── sense_hat.py      # Sense HAT (B) integration
│   │   └── kinematics.py     # Inverse kinematics
│   ├── dance/             # Dance core
│   │   ├── beat_detector.py  # Always-on FFT beat detection
│   │   ├── dance_engine.py   # Routine execution
│   │   ├── move_library.py   # 36 pre-built moves
│   │   ├── dance_db.py       # SQLite dance database
│   │   └── dance_safety.py   # Dance-specific safety
│   ├── learning/          # Learning pipeline
│   │   ├── dance_learner.py  # YouTube → pose → move
│   │   ├── iteration_engine.py # Expected vs actual refinement
│   │   └── voice_learner.py  # Voice command fine-tuning
│   ├── brain/             # Agent integration
│   │   ├── cortex.py         # Hermes agent bridge
│   │   ├── phrase_cache.py   # 3-tier SQLite cache
│   │   └── intent_parser.py  # Intent classification
│   ├── voice/             # Voice pipeline
│   │   ├── stt.py            # Speech-to-text
│   │   └── tts.py            # Text-to-speech
│   └── web/               # Web dashboard
│       └── server.py         # FastAPI + WebSocket
├── tests/                 # Test suite
│   └── conftest.py        # Mock fixtures
├── scripts/
│   └── seed_phrases.py    # 500+ phrase seeder
├── pyproject.toml
└── README.md
```

## Configuration

All settings via `DANCE_ROBOT_` environment variables or `.env` file:

```bash
# Hardware mode
DANCE_ROBOT_HARDWARE_MODE=real     # or mock (default)

# Safety
DANCE_ROBOT_SAFETY__LEVEL=child    # child, adult, expert, disabled

# Cloud LLM
DANCE_ROBOT_CORTEX__CLOUD_BASE_URL=https://api.ollama.cloud
DANCE_ROBOT_CORTEX__CLOUD_MODEL=llama3.2:3b

# Dance
DANCE_ROBOT_DANCE__AUTO_DANCE=true
DANCE_ROBOT_BEAT_DETECTOR__MOCK_BPM=120
```

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests (all mock-mode, no hardware needed)
pytest tests/ -v

# Run specific test file
pytest tests/test_dance_db.py -v

# Lint
ruff check dance_robot/
```

## Pi-to-Hexapod Connection

The Raspberry Pi 5 connects to the 18DOF hexapod via:

| Connection | Pi Pin | Hexapod |
|-----------|--------|---------|
| I2C SDA | GPIO 2 (Pin 3) | PCA9685 SDA |
| I2C SCL | GPIO 3 (Pin 5) | PCA9685 SCL |
| 5V Power | Pin 2/4 | Servo power rail |
| GND | Pin 6/9 | Common ground |
| Sense HAT | GPIO header | Attached directly |

**Servo mapping**: 6 legs × 3 joints (coxa/femur/tibia) = 18 channels on PCA9685 (I2C 0x40).

## License

MIT — see [LICENSE](LICENSE)

---

*Built with ❤️ for African dance, robotics, and the joy of movement.*
