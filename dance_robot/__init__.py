# __init__.py — Dance Robot: AI-powered hexapod dance robot
#
# Dance Robot is an 18DOF hexapod dance robot running on Raspberry Pi 5 (8GB)
# with Sense HAT (B), powered by onboard Hermes Agent with cloud LLM.
# It learns African dances from YouTube, iteratively refines them, and
# curates a dance database.
#
# Architecture:
#
#   ┌─────────────────────────────────────────────────────────────────────┐
#   │                      DANCE ROBOT BRAIN                              │
#   │                                                                     │
#   │  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐            │
#   │  │  Camera  │  │ Sense HAT│  │Ultrasonic│  │ Battery  │  SENSORS  │
#   │  │  Module  │  │  (IMU+B) │  │  Module  │  │ Monitor  │            │
#   │  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘            │
#   │       └──────────────┴──────────────┴─────────────┘                  │
#   │                          ▼                                          │
#   │                   ┌──────────────┐                                  │
#   │                   │   EVENT BUS   │  ← async pub/sub               │
#   │                   │  (asyncio)    │                                  │
#   │                   └──────┬───────┘                                  │
#   │              ┌──────────┼──────────────┐                            │
#   │              ▼          ▼              ▼                            │
#   │     ┌────────────┐ ┌──────────┐ ┌────────────┐                     │
#   │     │   CORTEX   │ │ SAFETY   │ │  PERIPHERALS│                     │
#   │     │ (LLM brain)│ │ GOVERNOR │ │ (OLED/LED) │                     │
#   │     └─────┬──────┘ └────┬─────┘ └────────────┘                     │
#   │           │              │                                         │
#   │           ▼              ▼                                         │
#   │     ┌──────────────────────────┐                                   │
#   │     │    DANCE ENGINE          │                                   │
#   │     │  (beat detection + IK)   │  ACTUATORS                       │
#   │     └────────────┬─────────────┘                                   │
#   │                  ▼                                                  │
#   │     ┌──────────────────────────┐                                   │
#   │     │   SERVO DRIVER (PCA9685)│  → 18 metal-gear servos           │
#   │     └──────────────────────────┘                                   │
#   │                                                                     │
#   │   ┌──────────────────────────────────────────────────────────┐     │
#   │   │  WEB DASHBOARD (FastAPI + WebSocket)  +  VOICE PIPELINE   │     │
#   │   └──────────────────────────────────────────────────────────┘     │
#   └─────────────────────────────────────────────────────────────────────┘
#
# 18 servos = 6 legs × 3 joints (coxa/femur/tibia)
# LLM Mode: Ollama Cloud (default) → Ollama Local (fallback/swap)
#
# ──────────────────────────────────────────────────────────────────────

__version__ = "0.1.0"
__all__ = ["__version__"]
