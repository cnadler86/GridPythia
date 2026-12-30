"""Module-level singleton state shared across all HTTP requests.

Objects here are intentionally global because they hold expensive compiled
models (CVXPY) and internal provider caches (TimeBucketCache) that must
survive between individual requests.

Mutated only by :mod:`GridPythia.server.services` functions.
"""

from __future__ import annotations

import asyncio
import threading
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import WebSocket

if TYPE_CHECKING:
    from GridPythia.config import AppConfig
    from GridPythia.optimization.solution import LinearSolution
    from GridPythia.optimization.solver import LinearOptimizer
    from GridPythia.prediction.prediction import PredictionData, PredictionSetup

from GridPythia.coordination.inverter_coordinator import InverterCoordinator

# ── Config path ───────────────────────────────────────────────────────────
# Set once by create_app() before the first request arrives.
config_path: Path = Path("config.yaml")

# ── Provider singleton ────────────────────────────────────────────────────
providers: "PredictionSetup | None" = None
providers_config_mtime: float = 0.0

# ── Parsed config cache ───────────────────────────────────────────────────
# Avoid reparsing YAML and rebuilding AppConfig on each request when unchanged.
config_cache: "AppConfig | None" = None
config_cache_raw: dict[str, Any] | None = None
config_cache_mtime: float = -1.0

# ── Optimizer singleton ───────────────────────────────────────────────────
# The CVXPY model is compiled once per LinearOptimizer instance and reused
# across calls via _update_runtime_parameters().
optimizer: "LinearOptimizer | None" = None
optimizer_config_mtime: float = 0.0
_optimizer_lock: "asyncio.Lock | None" = None
_optimizer_lock_init_guard = threading.Lock()


def get_optimizer_lock() -> asyncio.Lock:
    """Return (creating lazily) the asyncio lock that serialises solver calls."""
    global _optimizer_lock  # noqa: PLW0603
    if _optimizer_lock is not None:
        return _optimizer_lock
    with _optimizer_lock_init_guard:
        if _optimizer_lock is None:
            _optimizer_lock = asyncio.Lock()
    return _optimizer_lock


# ── Partial-fetch retry state ─────────────────────────────────────────────
# Background task retrying failed providers; cancelled and replaced on each new fetch.
_retry_task: "asyncio.Task | None" = None

# ── MQTT connection state ─────────────────────────────────────────────────
# Flipped to True by the MQTT gateway when the broker connection is established.
mqtt_connected: bool = False

# The MqttGateway instance when running; None otherwise.
# Used by the optimization router to publish plans after each solve.
if TYPE_CHECKING:
    from GridPythia.server.mqtt_gateway import MqttGateway

mqtt_gateway: "MqttGateway | None" = None

# ── Solution cache ────────────────────────────────────────────────────────
# Avoids recomputing optimization when navigating back after closure.
# Invalidated on config changes or when stale.
solution_cache: dict | None = None
solution_cache_ts: datetime | None = None
SOLUTION_CACHE_TTL_S: float = 3600.0  # 1 hour

# ── Chart cache (serialized Plotly JSON) ─────────────────────────────────
# Bounded LRU to keep RSS stable on constrained targets.
CHART_CACHE_MAX_ENTRIES: int = 16
chart_cache: "OrderedDict[str, dict[str, Any]]" = OrderedDict()

# ── Prediction result cache (PredictionData + errors) ────────────────────
# Caches fetch results by timestamp slot to avoid redundant HTTP calls.
# Key format: "pred:<slot_timestamp>:<config_hash>"
# Avoids network fetches when the same slot is requested within TTL window.
PREDICTION_CACHE_MAX_ENTRIES: int = 8  # Keep RSS low on memory-constrained targets
PREDICTION_CACHE_TTL_S: float = 900.0  # 15 minutes
prediction_result_cache: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
prediction_result_cache_ts: dict[str, datetime] = {}

# ── Latest prediction snapshot for lazy tab chart rendering ───────────────
latest_prediction_data: "PredictionData | None" = None
latest_prediction_forecast_from: datetime | None = None
latest_prediction_chart_scope: str | None = None

# ── Latest optimization snapshot for lazy inverter chart rendering ────────
latest_optimization_solution: "LinearSolution | None" = None
latest_optimization_optimizer: "LinearOptimizer | None" = None
latest_optimization_fetch_pdata: "PredictionData | None" = None
latest_optimization_forecast_from: datetime | None = None
latest_optimization_chart_scope: str | None = None

# ── Inverter coordinator ──────────────────────────────────────────────────
# Tracks real-time inverter states (SoC, mode).  max_age_s is updated from
# the ServerConfig when the config is first loaded.
coordinator: InverterCoordinator = InverterCoordinator()

# ── Appliance load forecasts ──────────────────────────────────────────────
# Maps appliance_id → list of raw forecast slots [{"time": ISO-str, "load_wh": float}].
# Updated by the MQTT gateway (retained topic) or via the HTTP appliance endpoint.
appliance_forecasts: dict[str, list[dict]] = {}

# ── Vacation mode ─────────────────────────────────────────────────────────
# When True the load forecast uses the minimum (vacation) profile instead of
# the regular weekday/weekend profile.  Toggled via PUT /api/vacation_mode.
vacation_mode: bool = False

# ── Scheduler next-run info ───────────────────────────────────────────────
# Set by run_scheduler() each cycle so WS clients can be hydrated on connect.
# Keys: dispatch_slot (ISO str), run_at (ISO str), lead_s (float).
scheduler_next_info: "dict | None" = None

# ── Auto-updater ──────────────────────────────────────────────────────────
# Created by create_app() when update.mode != off; None otherwise.
if TYPE_CHECKING:
    from GridPythia.services.updater import AutoUpdater

auto_updater: "AutoUpdater | None" = None
_update_lock: "asyncio.Lock | None" = None
_update_lock_init_guard = threading.Lock()
update_in_progress: bool = False


def get_update_lock() -> asyncio.Lock:
    """Return (creating lazily) the asyncio lock that serialises manual updates."""
    global _update_lock  # noqa: PLW0603
    if _update_lock is not None:
        return _update_lock
    with _update_lock_init_guard:
        if _update_lock is None:
            _update_lock = asyncio.Lock()
    return _update_lock


class DashboardWebSocketHub:
    """Track dashboard websocket clients and broadcast JSON events."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._clients.add(ws)

    async def disconnect(self, ws: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(ws)

    async def broadcast(self, event: dict) -> None:
        async with self._lock:
            targets = list(self._clients)

        stale: list[WebSocket] = []
        for ws in targets:
            try:
                await ws.send_json(event)
            except Exception:
                stale.append(ws)

        if not stale:
            return

        async with self._lock:
            for ws in stale:
                self._clients.discard(ws)


ws_hub = DashboardWebSocketHub()
