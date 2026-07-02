# dance_robot.web — Web dashboard and API
#
# This package provides the web interface for the dance robot:
#   1. server.py — FastAPI + WebSocket dashboard
#
# Architecture:
#   Browser ←→ WebSocket ←→ WebServer ←→ EventBus ←→ Robot Modules
#   Browser ←→ REST API ←→ WebServer ←→ Robot State
#
# Reference: Weaver at /home/walker/projects/weaver/weaver/web/ for patterns.

from __future__ import annotations

try:
    from dance_robot.web.server import WebServer, WebConfig
    _HAS_WEB = True
except ImportError:
    _HAS_WEB = False

__all__ = [
    "WebServer",
    "WebConfig",
]
