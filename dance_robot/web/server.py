# server.py — FastAPI + WebSocket dashboard for the dance robot
#
# This is the web interface for the dance robot. It provides:
# 1. A real-time dashboard showing all sensor data, dance state, learning status
# 2. WebSocket for bidirectional communication (control robot from browser)
# 3. REST API for programmatic control
# 4. Static file serving for the dashboard HTML/JS
#
# The dashboard is designed to be FAST — it runs on the Pi's local network
# and responds in <100ms. No external dependencies, no CDN, no build step.
# Pure vanilla JS + WebSocket for real-time updates.
#
# Endpoints:
#   GET  /                  — Dashboard HTML
#   GET  /api/status        — Full robot status
#   GET  /api/dances        — List all dances in database
#   GET  /api/dances/{id}   — Get specific dance details
#   GET  /api/iterations/{dance_id} — Iteration history for a dance
#   POST /api/dance/start   — Start a dance routine
#   POST /api/dance/stop    — Stop current dance
#   POST /api/learn         — Trigger learning from YouTube
#   GET  /api/sensors       — Current sensor readings
#   GET  /api/health        — Health check
#   WS   /ws                — WebSocket for live telemetry
#
# ──────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

# ─── Mock-safe imports ───────────────────────────────────────────────────

try:
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import HTMLResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles
    import uvicorn
    _HAS_FASTAPI = True
except ImportError:
    _HAS_FASTAPI = False
    logger.warning("FastAPI/uvicorn not installed — web server will use mock mode")


# ─── Data Classes ─────────────────────────────────────────────────────────


@dataclass
class WebConfig:
    """Configuration for the web server.

    Attributes:
        host: Host to bind to (0.0.0.0 for all interfaces)
        port: Port to listen on
        ws_ping_interval: WebSocket ping interval (seconds)
        ws_ping_timeout: WebSocket ping timeout (seconds)
        auth_enabled: Whether to require auth token
        auth_token: Auth token for API access
        static_dir: Directory for static files (dashboard HTML/JS)
        cors_origins: Allowed CORS origins
        mock_mode: If True, runs without actual FastAPI
    """
    host: str = "0.0.0.0"
    port: int = 8080
    ws_ping_interval: float = 30.0
    ws_ping_timeout: float = 10.0
    auth_enabled: bool = False
    auth_token: str = ""
    static_dir: str = "web/static"
    cors_origins: list[str] = field(default_factory=lambda: ["*"])
    mock_mode: bool = False


@dataclass
class RobotState:
    """Aggregated robot state for the dashboard.

    This is a read-only snapshot that the dashboard displays.
    Updated by the web server from sensor/dance data.
    """
    # Dance state
    dance_state: str = "idle"
    current_routine: str = ""
    bpm: float = 0.0
    music_genre: str = ""
    beat_detected: bool = False

    # Learning state
    learning_active: bool = False
    learning_progress: str = ""
    iteration_count: int = 0
    iteration_delta: float = 0.0

    # Sensors
    battery_voltage: float = 8.4
    battery_percent: float = 100.0
    cpu_temp: float = 45.0
    obstacle_distance: float | None = None
    body_tilt: float = 0.0
    human_detected: bool = False
    human_distance: float | None = None

    # Safety
    estop_active: bool = False
    safety_level: str = "child"
    safety_violations: int = 0

    # System
    llm_mode: str = "cloud"
    llm_thinking: bool = False
    last_voice_command: str = ""
    uptime: float = field(default_factory=time.time)
    servo_positions: list[float] = field(default_factory=lambda: [90.0] * 18)

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-compatible dict."""
        return {
            "dance_state": self.dance_state,
            "current_routine": self.current_routine,
            "bpm": round(self.bpm, 1),
            "music_genre": self.music_genre,
            "beat_detected": self.beat_detected,
            "learning_active": self.learning_active,
            "learning_progress": self.learning_progress,
            "iteration_count": self.iteration_count,
            "iteration_delta": round(self.iteration_delta, 3),
            "battery_voltage": round(self.battery_voltage, 2),
            "battery_percent": round(self.battery_percent, 1),
            "cpu_temp": round(self.cpu_temp, 1),
            "obstacle_distance": self.obstacle_distance,
            "body_tilt": round(self.body_tilt, 1),
            "human_detected": self.human_detected,
            "human_distance": self.human_distance,
            "estop_active": self.estop_active,
            "safety_level": self.safety_level,
            "safety_violations": self.safety_violations,
            "llm_mode": self.llm_mode,
            "llm_thinking": self.llm_thinking,
            "last_voice_command": self.last_voice_command,
            "uptime_seconds": round(time.time() - self.uptime, 0),
            "servo_positions": [round(p, 1) for p in self.servo_positions],
        }


# ─── Connection Manager ───────────────────────────────────────────────────


class ConnectionManager:
    """Manages active WebSocket connections.

    Each connected client (browser tab, phone) gets a WebSocket.
    We broadcast state updates to all connected clients.
    """

    def __init__(self) -> None:
        self.active: list[WebSocket] = []

    async def connect(self, ws: WebSocket) -> None:
        """Accept a new WebSocket connection."""
        await ws.accept()
        self.active.append(ws)
        logger.info(f"WebSocket client connected (total: {len(self.active)})")

    def disconnect(self, ws: WebSocket) -> None:
        """Remove a disconnected WebSocket."""
        if ws in self.active:
            self.active.remove(ws)
        logger.info(f"WebSocket client disconnected (total: {len(self.active)})")

    async def broadcast(self, message: dict[str, Any]) -> None:
        """Send a message to all connected clients."""
        if not self.active:
            return
        dead = []
        for ws in self.active:
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


# ─── WebServer ─────────────────────────────────────────────────────────────


class WebServer:
    """FastAPI + WebSocket dashboard for the dance robot.

    Provides REST API endpoints and a WebSocket for real-time telemetry.
    Serves a static dashboard HTML page.

    Lifecycle:
        server = WebServer(config)
        await server.start()
        # ... server runs in background ...
        await server.stop()

    Attributes:
        config: WebConfig instance
        _state: RobotState for the dashboard
        _manager: ConnectionManager for WebSockets
        _app: FastAPI application
        _server_task: Background uvicorn task
        _mock_mode: True if FastAPI is not available
    """

    def __init__(self, config: WebConfig | None = None) -> None:
        """Initialize the web server.

        Args:
            config: WebConfig instance. If None, uses defaults.
        """
        self.config: WebConfig = config or WebConfig()
        self._state: RobotState = RobotState()
        self._manager: ConnectionManager = ConnectionManager()
        self._app: FastAPI | None = None
        self._server_task: asyncio.Task | None = None
        self._running: bool = False
        self._mock_mode: bool = self.config.mock_mode or not _HAS_FASTAPI

        # Mock dance database (in production, this is dance_db.py)
        self._mock_dances: list[dict[str, Any]] = [
            {
                "id": "1", "name": "Azonto Basic", "genre": "azonto",
                "bpm": 125.0, "moves": 16, "quality_score": 0.85,
                "source": "YouTube", "created_at": time.time() - 86400,
            },
            {
                "id": "2", "name": "Gwara Gwara Flow", "genre": "gwara_gwara",
                "bpm": 127.0, "moves": 20, "quality_score": 0.78,
                "source": "YouTube", "created_at": time.time() - 43200,
            },
            {
                "id": "3", "name": "Amapiano Stomp", "genre": "amapiano",
                "bpm": 113.0, "moves": 24, "quality_score": 0.92,
                "source": "Learned", "created_at": time.time() - 21600,
            },
        ]

        # Mock iteration history
        self._mock_iterations: dict[str, list[dict[str, Any]]] = {
            "1": [
                {"iteration": 1, "delta": 0.45, "steps": 3, "strategies": ["angle_correction"]},
                {"iteration": 2, "delta": 0.22, "steps": 2, "strategies": ["timing_adjustment"]},
                {"iteration": 3, "delta": 0.08, "steps": 1, "strategies": ["transition_smoothing"]},
            ],
        }

    async def start(self) -> None:
        """Start the web server.

        Creates the FastAPI app and starts uvicorn in the background.
        """
        logger.info(f"🌐 Web server starting on {self.config.host}:{self.config.port}")

        if self._mock_mode:
            logger.info("🌐 Web server running in MOCK mode (no FastAPI)")
            self._running = True
            return

        # Build the FastAPI app
        self._app = self._build_app()

        # Start uvicorn in background
        config = uvicorn.Config(
            self._app,
            host=self.config.host,
            port=self.config.port,
            log_level="info",
            access_log=False,
        )
        server = uvicorn.Server(config)

        self._running = True
        self._server_task = asyncio.create_task(server.serve())

        # Start broadcast loop
        asyncio.create_task(self._broadcast_loop())

        logger.info(f"✅ Web server online at http://{self.config.host}:{self.config.port}")

    async def stop(self) -> None:
        """Stop the web server."""
        logger.info("🌐 Web server shutting down...")
        self._running = False

        if self._server_task:
            self._server_task.cancel()
            try:
                await self._server_task
            except asyncio.CancelledError:
                pass
            self._server_task = None

        logger.info("Web server stopped")

    # ─── App Builder ──────────────────────────────────────────────────

    def _build_app(self) -> FastAPI:
        """Build the FastAPI application with all routes.

        Returns:
            Configured FastAPI app.
        """
        app = FastAPI(
            title="Dance Robot Brain",
            description="AI-powered hexapod dance robot control dashboard",
            version="0.1.0",
        )

        # CORS
        app.add_middleware(
            CORSMiddleware,
            allow_origins=self.config.cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        # Static files
        static_path = Path(self.config.static_dir)
        if static_path.exists():
            app.mount("/static", StaticFiles(directory=str(static_path)), name="static")

        # ─── Routes ───────────────────────────────────────────────

        @app.get("/", response_class=HTMLResponse)
        async def dashboard():
            """Serve the main dashboard HTML page."""
            html_path = static_path / "index.html"
            if html_path.exists():
                return HTMLResponse(html_path.read_text())
            return HTMLResponse(
                "<h1>🕺 Dance Robot Brain</h1>"
                "<p>Dashboard not found. Create web/static/index.html to see the dashboard.</p>"
                "<p>API available at <a href='/api/status'>/api/status</a></p>"
            )

        @app.get("/api/status")
        async def api_status():
            """Get full robot status."""
            return JSONResponse(self._state.to_dict())

        @app.get("/api/dances")
        async def api_dances():
            """List all dances in the database."""
            return JSONResponse(self._mock_dances)

        @app.get("/api/dances/{dance_id}")
        async def api_dance_detail(dance_id: str):
            """Get details for a specific dance."""
            for dance in self._mock_dances:
                if dance["id"] == dance_id:
                    return JSONResponse(dance)
            return JSONResponse({"error": "Dance not found"}, status_code=404)

        @app.get("/api/iterations/{dance_id}")
        async def api_iterations(dance_id: str):
            """Get iteration history for a dance."""
            iterations = self._mock_iterations.get(dance_id, [])
            return JSONResponse(iterations)

        @app.post("/api/dance/start")
        async def api_dance_start(dance_name: str = "", genre: str = ""):
            """Start a dance routine."""
            self._state.dance_state = "dancing"
            self._state.current_routine = dance_name or "Azonto Basic"
            logger.info(f"🎵 Dance started: {self._state.current_routine}")
            return JSONResponse({
                "status": "started",
                "routine": self._state.current_routine,
            })

        @app.post("/api/dance/stop")
        async def api_dance_stop():
            """Stop the current dance."""
            self._state.dance_state = "idle"
            self._state.current_routine = ""
            logger.info("🎵 Dance stopped")
            return JSONResponse({"status": "stopped"})

        @app.post("/api/learn")
        async def api_learn(query: str = ""):
            """Trigger learning from YouTube."""
            self._state.learning_active = True
            self._state.learning_progress = f"Searching for: {query}"
            logger.info(f"📚 Learning triggered: '{query}'")
            return JSONResponse({
                "status": "learning_started",
                "query": query,
            })

        @app.get("/api/sensors")
        async def api_sensors():
            """Get current sensor readings."""
            return JSONResponse({
                "battery_voltage": self._state.battery_voltage,
                "battery_percent": self._state.battery_percent,
                "cpu_temp": self._state.cpu_temp,
                "obstacle_distance": self._state.obstacle_distance,
                "body_tilt": self._state.body_tilt,
                "human_detected": self._state.human_detected,
                "human_distance": self._state.human_distance,
            })

        @app.get("/api/health")
        async def api_health():
            """Health check endpoint."""
            return JSONResponse({
                "status": "ok",
                "robot": "Dance Robot",
                "uptime": round(time.time() - self._state.uptime, 0),
                "dance_state": self._state.dance_state,
            })

        @app.post("/api/estop")
        async def api_estop():
            """Trigger emergency stop."""
            self._state.estop_active = True
            self._state.dance_state = "idle"
            logger.warning("🚨 E-STOP triggered via API")
            return JSONResponse({"status": "estop_activated"})

        @app.post("/api/estop/clear")
        async def api_estop_clear():
            """Clear emergency stop."""
            self._state.estop_active = False
            logger.info("E-STOP cleared via API")
            return JSONResponse({"status": "estop_cleared"})

        @app.post("/api/voice")
        async def api_voice(text: str = ""):
            """Send a voice/text command."""
            self._state.last_voice_command = text
            logger.info(f"🎤 Voice command via API: '{text}'")
            return JSONResponse({"status": "received", "text": text})

        # ─── WebSocket ────────────────────────────────────────────

        @app.websocket("/ws")
        async def websocket_endpoint(ws: WebSocket):
            """WebSocket for real-time bidirectional communication.

            Client → Server:
            - {"type": "command", "action": "start_dance", "dance": "Azonto"}
            - {"type": "voice", "text": "start dancing"}
            - {"type": "estop"}
            - {"type": "estop_clear"}

            Server → Client:
            - {"type": "state", "data": {...}}  (2x per second)
            """
            await self._manager.connect(ws)

            try:
                while True:
                    data = await ws.receive_text()
                    try:
                        msg = json.loads(data)
                    except json.JSONDecodeError:
                        await ws.send_json({"type": "error", "message": "Invalid JSON"})
                        continue

                    msg_type = msg.get("type", "")

                    if msg_type == "command":
                        action = msg.get("action", "")
                        if action == "start_dance":
                            self._state.dance_state = "dancing"
                            self._state.current_routine = msg.get("dance", "Unknown")
                        elif action == "stop_dance":
                            self._state.dance_state = "idle"
                            self._state.current_routine = ""
                        await ws.send_json({"type": "ack", "action": action})

                    elif msg_type == "voice":
                        text = msg.get("text", "")
                        self._state.last_voice_command = text
                        await ws.send_json({"type": "ack", "voice": text})

                    elif msg_type == "estop":
                        self._state.estop_active = True
                        self._state.dance_state = "idle"
                        await ws.send_json({"type": "ack", "estop": True})

                    elif msg_type == "estop_clear":
                        self._state.estop_active = False
                        await ws.send_json({"type": "ack", "estop": False})

                    else:
                        await ws.send_json({"type": "error", "message": f"Unknown type: {msg_type}"})

            except WebSocketDisconnect:
                self._manager.disconnect(ws)
            except Exception as e:
                logger.error(f"WebSocket error: {e}")
                self._manager.disconnect(ws)

        return app

    # ─── Broadcast Loop ──────────────────────────────────────────────

    async def _broadcast_loop(self) -> None:
        """Periodically broadcast robot state to all WebSocket clients."""
        while self._running:
            try:
                await self._manager.broadcast({
                    "type": "state",
                    "data": self._state.to_dict(),
                    "timestamp": time.time(),
                })
            except Exception as e:
                logger.error(f"Broadcast error: {e}")
            await asyncio.sleep(0.5)  # 2 updates per second

    # ─── State Update API ────────────────────────────────────────────

    def update_state(self, **kwargs: Any) -> None:
        """Update the robot state for the dashboard.

        Other modules call this to push updates to the web dashboard.

        Args:
            **kwargs: Key-value pairs to update in the state.
        """
        for key, value in kwargs.items():
            if hasattr(self._state, key):
                setattr(self._state, key, value)

    def get_app(self) -> Any:
        """Get the FastAPI app (for testing or custom mounting).

        Returns:
            The FastAPI application, or None if in mock mode.
        """
        return self._app

    # ─── Stats ────────────────────────────────────────────────────────

    def get_stats(self) -> dict[str, Any]:
        """Get web server statistics.

        Returns:
            Dict with stats.
        """
        return {
            "mock_mode": self._mock_mode,
            "host": self.config.host,
            "port": self.config.port,
            "ws_clients": len(self._manager.active) if self._manager else 0,
            "dance_state": self._state.dance_state,
        }
