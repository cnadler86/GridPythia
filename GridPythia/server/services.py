"""Business-logic helpers for the GridPythia API server.

All provider / inverter construction, singleton management, chart building
and plan serialisation live here.  FastAPI router handlers import from this
module rather than embedding logic inline.
"""

from __future__ import annotations

import bisect
import copy
import hashlib
import json
import os
import tempfile
import time
from dataclasses import replace as _dc_replace
from datetime import datetime, timezone
from math import floor
from typing import Any, Iterable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import yaml

# plotly.graph_objects is imported lazily in fig_to_dict() to avoid pulling
# narwhals (56 modules) via _plotly_utils at server startup.
from structlog import get_logger

import GridPythia.server.state as state
from GridPythia.config import AppConfig, config_log_summary
from GridPythia.config.server import UpdateMode
from GridPythia.coordination.inverter_coordinator import InverterCoordinator
from GridPythia.optimization.solution import OptimizationObjective
from GridPythia.optimization.solver import LinearOptimizer
from GridPythia.optimization.terminal_soc import TerminalSoCMode
from GridPythia.prediction.factory import build_prediction_setup
from GridPythia.prediction.prediction import PredictionData, PredictionSetup
from GridPythia.server.models import (
    FullConfigUpdateRequest,
    InverterPlanResponse,
    InverterPlanStep,
)
from GridPythia.server.plan_utils import stitch_current_slot_from_previous_plan
from GridPythia.simulation.devices import InverterMode
from GridPythia.simulation.devices.battery import Battery
from GridPythia.simulation.devices.inverterbase import InverterBase

logger = get_logger(__name__)

_MODE_NAMES: dict[int, str] = {m.value: m.name for m in InverterMode}
_VALID_OPTIMIZATION_INTERVALS = {1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30, 60}
_SECRET_MASK = "********"  # noqa: S105
_fallback_outdoor_temp_cache: dict[tuple[float, float], tuple[float, float]] = {}


def _json_hash(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(raw.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]


def _inverter_config_signature(cfg: AppConfig) -> str:
    payload = {
        "inverters": [
            {
                "device_id": inv.device_id,
                "battery_id": inv.battery_id,
                "has_pv": inv.has_pv,
                "max_out": float(inv.max_ac_output_power_w),
                "max_ch": float(inv.max_ac_charge_power_w),
                "zfi": bool(inv.zero_feed_in),
            }
            for inv in cfg.optimization.inverters
        ]
    }
    return _json_hash(payload)


def _series_signature(arr: np.ndarray | None) -> str:
    if arr is None:
        return "none"
    if arr.size == 0:
        return "empty"
    a = np.asarray(arr, dtype=np.float64)
    return f"{a.size}:{a[0]:.3f}:{a[-1]:.3f}:{float(np.sum(a)):.3f}"


def prediction_chart_scope(
    cfg: AppConfig,
    pdata: PredictionData,
    forecast_from: datetime | None,
) -> str:
    """Create a stable prediction chart scope key.

    Key dimensions intentionally include horizon start, dt, forecast stamp and
    inverter config. Lightweight numeric signatures are added to avoid false
    cache hits when data changes without forecast stamp changes.

    Timestamps are rounded to the configured prediction grid (dt_hours) to
    improve cache stability and keep scope semantics aligned with slot size.
    """

    # Round timestamps to prediction-slot boundaries for stable scope.
    def round_to_grid(ts: datetime, dt_hours: float) -> str:
        epoch = ts.timestamp()
        step_s = max(1.0, float(dt_hours) * 3600.0)
        rounded_epoch = floor(epoch / step_s) * step_s
        rounded_ts = datetime.fromtimestamp(rounded_epoch, tz=ts.tzinfo)
        return rounded_ts.isoformat()

    first_ts = round_to_grid(pdata.timestamps[0], pdata.dt_hours) if pdata.timestamps else "none"
    last_ts = round_to_grid(pdata.timestamps[-1], pdata.dt_hours) if pdata.timestamps else "none"
    pv_sig = {
        inv_id: _series_signature(np.asarray(vals, dtype=np.float64))
        for inv_id, vals in sorted(pdata.pv_by_inverter.items())
    }
    weather_sig = {
        ch: _series_signature(np.asarray(vals, dtype=np.float64))
        for ch, vals in sorted((pdata.weather_by_channel or {}).items())
    }
    payload = {
        "kind": "prediction",
        "horizon_start": first_ts,
        "horizon_end": last_ts,
        "dt_hours": float(pdata.dt_hours),
        "forecast_stamp": forecast_from.isoformat() if forecast_from is not None else None,
        "inverter_cfg": _inverter_config_signature(cfg),
        "load": _series_signature(np.asarray(pdata.base_load_wh, dtype=np.float64)),
        "elec": _series_signature(
            None
            if pdata.electricprice is None
            else np.asarray(pdata.electricprice, dtype=np.float64)
        ),
        "feed": _series_signature(
            None if pdata.feedintariff is None else np.asarray(pdata.feedintariff, dtype=np.float64)
        ),
        "pv": pv_sig,
        "weather": weather_sig,
    }
    return _json_hash(payload)


def optimization_chart_scope(
    cfg: AppConfig,
    pdata: PredictionData,
    forecast_from: datetime | None,
    solution: Any,
) -> str:
    """Create a stable optimization chart scope key."""
    base = prediction_chart_scope(cfg, pdata, forecast_from)
    payload = {
        "kind": "optimization",
        "prediction_scope": base,
        "solver_status": getattr(solution, "solver_status", None),
        "solve_time_s": round(float(getattr(solution, "solve_time_s", 0.0)), 3),
    }
    return _json_hash(payload)


def _chart_cache_get(cache_key: str) -> dict[str, Any] | None:
    cached = state.chart_cache.get(cache_key)
    if cached is None:
        return None
    state.chart_cache.move_to_end(cache_key)
    return cached


def _chart_cache_put(cache_key: str, chart: dict[str, Any]) -> None:
    state.chart_cache[cache_key] = chart
    state.chart_cache.move_to_end(cache_key)
    while len(state.chart_cache) > state.CHART_CACHE_MAX_ENTRIES:
        state.chart_cache.popitem(last=False)


def clear_chart_cache() -> None:
    state.chart_cache.clear()


# ── Prediction result cache ──────────────────────────────────────────────


def _prediction_cache_key(start_ts: datetime, cfg_mtime: float) -> str:
    """Generate cache key for prediction result based on start timestamp and config.

    Uses slot-aligned timestamp so requests within the same slot reuse cached data.
    Includes vacation_mode so toggling always produces a distinct cache entry.
    """
    # Use ISO format for stable string representation
    slot_str = start_ts.isoformat()
    cfg_hash = str(int(cfg_mtime * 1000))  # Convert mtime to stable string
    vac = "v1" if state.vacation_mode else "v0"
    return f"pred:{slot_str}:{cfg_hash}:{vac}"


def _prediction_cache_get(cache_key: str) -> dict[str, Any] | None:
    """Get cached prediction result if fresh, else None."""
    cached = state.prediction_result_cache.get(cache_key)
    if cached is None:
        return None

    # Check TTL
    cache_ts = state.prediction_result_cache_ts.get(cache_key)
    if cache_ts is None:
        return None

    age = (datetime.now(timezone.utc) - cache_ts).total_seconds()
    if age >= state.PREDICTION_CACHE_TTL_S:
        return None

    # Move to end (LRU behavior)
    state.prediction_result_cache.move_to_end(cache_key)
    return cached


def _prediction_cache_put(cache_key: str, result: dict[str, Any]) -> None:
    """Store prediction result and prune cache if needed."""
    state.prediction_result_cache[cache_key] = result
    state.prediction_result_cache_ts[cache_key] = datetime.now(timezone.utc)
    state.prediction_result_cache.move_to_end(cache_key)

    # Prune oldest entries if cache is full
    while len(state.prediction_result_cache) > state.PREDICTION_CACHE_MAX_ENTRIES:
        old_key = next(iter(state.prediction_result_cache))
        state.prediction_result_cache.pop(old_key, None)
        state.prediction_result_cache_ts.pop(old_key, None)


def clear_prediction_cache() -> None:
    """Invalidate prediction result cache (called on config change)."""
    state.prediction_result_cache.clear()
    state.prediction_result_cache_ts.clear()
    _fallback_outdoor_temp_cache.clear()


# ── Config loader ─────────────────────────────────────────────────────────


def snap_to_dt_grid(dt: datetime, dt_hours: float) -> datetime:
    """Round *dt* to the nearest dt_hours grid boundary.

    E.g. 13:07 with dt_hours=0.25 → 13:15; 13:04 → 13:00.
    Ensures pred.fetch() always receives an aligned start so the solver gets
    exactly round(hours/dt_hours) steps instead of +1.
    """
    step_s = dt_hours * 3600.0
    epoch = dt.timestamp()
    rounded_epoch = floor(epoch / step_s + 0.5) * step_s
    return datetime.fromtimestamp(rounded_epoch, tz=dt.tzinfo)


def load_config() -> tuple[AppConfig, dict[str, Any]]:
    """Parse the YAML config file with mtime cache; return ``(AppConfig, raw_dict)``."""
    path = state.config_path
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = -1.0

    if (
        state.config_cache is not None
        and state.config_cache_raw is not None
        and state.config_cache_mtime == mtime
    ):
        return state.config_cache, state.config_cache_raw

    old_mtime = state.config_cache_mtime
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg = AppConfig.from_dict(raw)
    state.config_cache = cfg
    state.config_cache_raw = raw
    state.config_cache_mtime = mtime
    logger.info(
        "configuration_loaded",
        config_path=str(path),
        **config_log_summary(cfg, path, raw),
    )
    if old_mtime >= 0.0 and old_mtime != mtime:
        clear_chart_cache()
        clear_prediction_cache()
        state.latest_prediction_data = None
        state.latest_prediction_forecast_from = None
        state.latest_prediction_chart_scope = None
        state.latest_optimization_solution = None
        state.latest_optimization_optimizer = None
        state.latest_optimization_fetch_pdata = None
        state.latest_optimization_forecast_from = None
        state.latest_optimization_chart_scope = None
    return cfg, raw


def _config_mtime_for_singletons() -> float:
    """Return config mtime with cache fast-path to avoid repeated stat() calls."""
    if state.config_cache is not None and state.config_cache_mtime >= 0.0:
        return state.config_cache_mtime
    try:
        return state.config_path.stat().st_mtime
    except OSError:
        return 0.0


def visible_prediction_tabs(cfg: AppConfig, raw_yaml: dict[str, Any]) -> list[str]:
    """Return backend-authoritative prediction tabs that should be rendered."""
    tabs: list[str] = []
    if cfg.prediction.electricprice.provider != "Fixed":
        tabs.append("tab-elecprice")
    if cfg.prediction.feedintariff.provider != "Fixed":
        tabs.append("tab-feedin")
    tabs.append("tab-load")
    tabs.append("tab-pv")
    if "weather" in raw_yaml.get("prediction", {}):
        tabs.append("tab-weather")
    return tabs


def _normalize_soc_limit_for_yaml(limit: int | dict[float | int, int]) -> int | dict[int | float, int]:
    """Convert SoC limits into clean, sorted YAML-native scalars or mappings."""
    if isinstance(limit, int) and not isinstance(limit, bool):
        return limit
    normalized: dict[int | float, int] = {}
    for temp, soc in sorted(limit.items(), key=lambda item: float(item[0])):
        temp_f = float(temp)
        key: int | float = int(temp_f) if temp_f.is_integer() else temp_f
        normalized[key] = int(soc)
    return normalized


def _prepare_yaml_dict(
    cfg: AppConfig,
    *,
    weather_enabled: bool,
    redact_secrets: bool = False,
) -> dict[str, Any]:
    """Build a YAML-safe dictionary from *cfg* without Python-specific tags."""
    data = cfg.model_dump(mode="python")

    # Convert enum to plain string so yaml.safe_dump never emits Python tags.
    data["server"]["update"]["mode"] = cfg.server.update.mode.value

    if not weather_enabled:
        data["prediction"].pop("weather", None)

    for battery in data.get("optimization", {}).get("batteries", []):
        battery["min_soc_percentage"] = _normalize_soc_limit_for_yaml(
            battery["min_soc_percentage"]
        )
        battery["max_soc_percentage"] = _normalize_soc_limit_for_yaml(
            battery["max_soc_percentage"]
        )

    if redact_secrets:
        mqtt_cfg = data.get("server", {}).get("mqtt", {})
        if mqtt_cfg.get("password"):
            mqtt_cfg["password"] = _SECRET_MASK
        om_cfg = data.get("prediction", {}).get("pvforecast", {}).get("openmeteo", {})
        if om_cfg.get("api_key"):
            om_cfg["api_key"] = _SECRET_MASK

    return data


def serialize_full_config(cfg: AppConfig, raw_yaml: dict[str, Any]) -> dict[str, Any]:
    """Serialize *cfg* with secrets redacted and a clean YAML preview."""
    weather_enabled = "weather" in raw_yaml.get("prediction", {})
    has_mqtt_password = bool(cfg.server.mqtt.password)
    has_openmeteo_api_key = bool(cfg.prediction.pvforecast.openmeteo.api_key)

    config_dict = cfg.model_dump(mode="json")
    config_dict["server"]["mqtt"]["password"] = ""
    config_dict["prediction"]["pvforecast"]["openmeteo"]["api_key"] = ""

    for battery in config_dict.get("optimization", {}).get("batteries", []):
        battery["min_soc_percentage"] = _normalize_soc_limit_for_yaml(
            battery["min_soc_percentage"]
        )
        battery["max_soc_percentage"] = _normalize_soc_limit_for_yaml(
            battery["max_soc_percentage"]
        )

    yaml_preview = yaml.safe_dump(
        _prepare_yaml_dict(cfg, weather_enabled=weather_enabled, redact_secrets=True),
        sort_keys=False,
        allow_unicode=True,
    )

    return {
        "config": config_dict,
        "weather_enabled": weather_enabled,
        "has_mqtt_password": has_mqtt_password,
        "has_openmeteo_api_key": has_openmeteo_api_key,
        "yaml_preview": yaml_preview,
    }


def validate_config_update(
    req: FullConfigUpdateRequest,
    old_cfg: AppConfig | None = None,
) -> tuple[AppConfig, dict[str, Any]]:
    """Validate a full config update request and preserve existing secrets when requested."""
    payload = copy.deepcopy(req.config)

    if old_cfg is not None:
        mqtt_dict = payload.setdefault("server", {}).setdefault("mqtt", {})
        if req.keep_mqtt_password and not mqtt_dict.get("password"):
            mqtt_dict["password"] = old_cfg.server.mqtt.password

        om_dict = (
            payload.setdefault("prediction", {})
            .setdefault("pvforecast", {})
            .setdefault("openmeteo", {})
        )
        if req.keep_openmeteo_api_key and not om_dict.get("api_key"):
            om_dict["api_key"] = old_cfg.prediction.pvforecast.openmeteo.api_key

    new_cfg = AppConfig.from_dict(payload)

    interval = new_cfg.server.scheduler.optimization_interval_minutes
    if interval not in _VALID_OPTIMIZATION_INTERVALS:
        raise ValueError(
            "server.scheduler.optimization_interval_minutes must be a divisor of 60 "
            f"({sorted(_VALID_OPTIMIZATION_INTERVALS)}), got {interval}"
        )

    try:
        ZoneInfo(new_cfg.server.timezone)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown IANA timezone: {new_cfg.server.timezone!r}") from exc

    scheduler = new_cfg.server.scheduler
    if scheduler.dispatch_buffer_seconds > scheduler.dispatch_buffer_max_seconds:
        raise ValueError(
            "server.scheduler.dispatch_buffer_seconds cannot exceed "
            "server.scheduler.dispatch_buffer_max_seconds"
        )

    battery_ids: set[str] = set()
    for battery in new_cfg.optimization.batteries:
        device_id = battery.device_id.strip()
        if not device_id:
            raise ValueError("Battery device_id must not be empty")
        if device_id in battery_ids:
            raise ValueError(f"Duplicate battery device_id: {device_id!r}")
        battery_ids.add(device_id)

    inverter_ids: set[str] = set()
    for inverter in new_cfg.optimization.inverters:
        device_id = inverter.device_id.strip()
        if not device_id:
            raise ValueError("Inverter device_id must not be empty")
        if device_id in inverter_ids:
            raise ValueError(f"Duplicate inverter device_id: {device_id!r}")
        inverter_ids.add(device_id)
        if inverter.battery_id and inverter.battery_id not in battery_ids:
            raise ValueError(
                f"Inverter {device_id!r} references unknown battery_id {inverter.battery_id!r}"
            )

    yaml_dict = _prepare_yaml_dict(
        new_cfg,
        weather_enabled=req.weather_enabled,
        redact_secrets=False,
    )
    return new_cfg, yaml_dict


def _invalidate_runtime_caches() -> None:
    """Clear all config-derived singletons and caches (including mtime guards)."""
    state.config_cache = None
    state.config_cache_raw = None
    state.config_cache_mtime = -1.0
    state.providers = None
    state.providers_config_mtime = 0.0
    state.optimizer = None
    state.optimizer_config_mtime = 0.0
    state.solution_cache = None
    state.solution_cache_ts = None
    clear_chart_cache()
    clear_prediction_cache()
    state.latest_prediction_data = None
    state.latest_prediction_forecast_from = None
    state.latest_prediction_chart_scope = None
    state.latest_optimization_solution = None
    state.latest_optimization_optimizer = None
    state.latest_optimization_fetch_pdata = None
    state.latest_optimization_forecast_from = None
    state.latest_optimization_chart_scope = None


def save_full_config(req: FullConfigUpdateRequest) -> dict[str, Any]:
    """Validate, atomically persist, and hot-reload ``config.yaml``."""
    old_cfg: AppConfig | None = None
    if state.config_path.exists():
        old_cfg, _ = load_config()

    new_cfg, yaml_dict = validate_config_update(req, old_cfg=old_cfg)

    restart_fields: list[str] = []
    if old_cfg is not None:
        if old_cfg.server.bind_host != new_cfg.server.bind_host:
            restart_fields.append("server.bind_host")
        if old_cfg.server.bind_port != new_cfg.server.bind_port:
            restart_fields.append("server.bind_port")
        if old_cfg.server.mqtt != new_cfg.server.mqtt:
            restart_fields.append("server.mqtt")

    yaml_text = yaml.safe_dump(yaml_dict, sort_keys=False, allow_unicode=True)

    state.config_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=state.config_path.parent,
            delete=False,
            suffix=".tmp",
        ) as tmp_file:
            tmp_file.write(yaml_text)
            tmp_path = tmp_file.name
        os.replace(tmp_path, state.config_path)
    except Exception:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise

    # Hot-reload optional auto-updater if settings changed.
    if old_cfg is None or old_cfg.server.update != new_cfg.server.update:
        if new_cfg.server.update.mode is UpdateMode.OFF:
            state.auto_updater = None
        else:
            from GridPythia.services.updater import AutoUpdater  # noqa: PLC0415

            state.auto_updater = AutoUpdater(
                mode=new_cfg.server.update.mode,
                branch=new_cfg.server.update.branch,
                remote=new_cfg.server.update.remote,
            )

    _invalidate_runtime_caches()
    reloaded_cfg, reloaded_raw = load_config()
    state.coordinator.max_age_s = reloaded_cfg.server.inverter_status_max_age_s

    serialized = serialize_full_config(reloaded_cfg, reloaded_raw)
    return {
        **serialized,
        "status": "ok",
        "restart_required": bool(restart_fields),
        "restart_fields": restart_fields,
    }


# ── Pure builder helpers ──────────────────────────────────────────────────


def build_providers(
    cfg: AppConfig,
    raw_yaml: dict[str, Any],
    *,
    fresh_instances: bool = False,
) -> PredictionSetup:
    """Instantiate all prediction providers from *AppConfig*.

    Thin wrapper around :func:`~GridPythia.prediction.factory.build_prediction_setup`
    that resolves relative paths against the server config location.
    """
    return build_prediction_setup(
        cfg,
        raw_yaml,
        state.config_path.parent,
        fresh_instances=fresh_instances,
    )


def build_inverters(cfg: AppConfig) -> list[InverterBase]:
    """Build *Battery* + *InverterBase* instances from config (no SoC overrides)."""
    batteries: dict[str, Battery] = {p.device_id: Battery(p) for p in cfg.optimization.batteries}
    inverters: list[InverterBase] = []
    for inv_params in cfg.optimization.inverters:
        bat = batteries.get(inv_params.battery_id) if inv_params.battery_id else None
        inverters.append(InverterBase(inv_params, battery=bat))
    if not inverters:
        raise RuntimeError("No inverters configured in optimization.inverters")
    return inverters


# ── Singleton management ──────────────────────────────────────────────────


def get_providers(cfg: AppConfig, raw_yaml: dict[str, Any]) -> PredictionSetup:
    """Return the persistent provider singleton, rebuilding only when the config changes.

    The singleton keeps the internal ``TimeBucketCache`` of ``ElecPriceEnergyCharts``
    alive across requests, avoiding redundant HTTP fetches.
    """
    mtime = _config_mtime_for_singletons()
    if state.providers is None or mtime != state.providers_config_mtime:
        state.providers = build_providers(cfg, raw_yaml, fresh_instances=True)
        state.providers_config_mtime = mtime
        logger.debug("providers_rebuilt", config_path=str(state.config_path))
    return state.providers


def get_optimizer(
    cfg: AppConfig,
    terminal_soc_mode: TerminalSoCMode = TerminalSoCMode.PRICE_BASED,
) -> LinearOptimizer:
    """Return the optimizer singleton, rebuilding only when the config changes.

    Reusing a ``LinearOptimizer`` instance allows CVXPY model reuse: the problem
    structure is compiled once and only runtime Parameters (price arrays, SoC
    start values) are updated on each call to ``solve()``.
    """
    mtime = _config_mtime_for_singletons()
    if state.optimizer is None or mtime != state.optimizer_config_mtime:
        objective = (
            OptimizationObjective.MAXIMIZE_SELF_CONSUMPTION
            if cfg.optimization.solver.objective == "self_consumption"
            else OptimizationObjective.MINIMIZE_COST
        )
        state.optimizer = LinearOptimizer(
            inverters=build_inverters(cfg),
            objective=objective,
            terminal_soc_mode=terminal_soc_mode,
            solver_opts=dict(cfg.optimization.solver.solver_opts),
        )
        state.optimizer_config_mtime = mtime
        # Sync coordinator max-age from server config
        state.coordinator.max_age_s = cfg.server.inverter_status_max_age_s
        logger.info("optimizer_rebuilt", objective=cfg.optimization.solver.objective)
    return state.optimizer


# ── Solution cache ───────────────────────────────────────────────────────


def get_cached_solution() -> dict | None:
    """Return cached solution when fresh, else None."""
    if state.solution_cache is None or state.solution_cache_ts is None:
        return None
    age = (datetime.now(timezone.utc) - state.solution_cache_ts).total_seconds()
    if age >= state.SOLUTION_CACHE_TTL_S:
        return None
    return state.solution_cache


def set_cached_solution(solution_dict: dict) -> None:
    """Store solution JSON and timestamp."""
    state.solution_cache = solution_dict
    state.solution_cache_ts = datetime.now(timezone.utc)


# ── SoC override mapping ──────────────────────────────────────────────────


def soc_overrides_wh_for_solver(
    optimizer: LinearOptimizer,
    battery_soc_pct_overrides: dict[str, float],
    soc_limits_pct: dict[str, tuple[float, float]] | None = None,
) -> dict[str, float]:
    """Map ``battery_id → %`` overrides to ``inverter_id → Wh`` for the solver.

    The solver accepts SoC keyed by *inverter* device-id (Wh absolute), while
    the API accepts it keyed by *battery* device-id (% relative).  This function
    performs the mapping and clamps values to [min_soc, max_soc].
    """
    if not battery_soc_pct_overrides:
        return {}
    result: dict[str, float] = {}
    for inv in optimizer.inverters:
        if inv.battery is None or not inv.parameters.battery_id:
            continue
        bat_id = inv.parameters.battery_id
        if bat_id not in battery_soc_pct_overrides:
            continue
        raw_pct = float(battery_soc_pct_overrides[bat_id])
        min_pct, max_pct = (
            soc_limits_pct[inv.device_id]
            if soc_limits_pct is not None and inv.device_id in soc_limits_pct
            else (inv.battery.min_soc_percentage, inv.battery.max_soc_percentage)
        )
        pct = float(
            np.clip(raw_pct, min_pct, max_pct)
        )
        result[inv.device_id] = (pct / 100.0) * float(inv.battery.capacity_wh)
    return result


def _optimizer_uses_temperature_soc_limits(optimizer: LinearOptimizer) -> bool:
    """Return True if any battery in *optimizer* uses a temperature lookup table."""
    return any(
        inv.battery is not None
        and (
            isinstance(inv.battery.parameters.min_soc_percentage, dict)
            or isinstance(inv.battery.parameters.max_soc_percentage, dict)
        )
        for inv in optimizer.inverters
    )


async def fetch_fallback_outdoor_temperature_c(
    cfg: AppConfig,
    timestamps: list[datetime],
    *,
    dt_hours: float,
    window_hours: float = 24.0,
) -> float | None:
    """Fetch 24h minimum outdoor temperature [°C] from Open-Meteo when weather is disabled."""
    if not timestamps:
        return None

    from GridPythia.optimization.runner import extract_min_temperature_c  # noqa: PLC0415
    from GridPythia.prediction.registry import provider_registry  # noqa: PLC0415

    cache_key = (round(float(cfg.prediction.latitude), 4), round(float(cfg.prediction.longitude), 4))
    ttl_h = cfg.prediction.weather.cache_ttl_hours
    ttl_s = (1.0 if ttl_h is None else float(ttl_h)) * 3600.0
    if ttl_s > 0:
        cached = _fallback_outdoor_temp_cache.get(cache_key)
        if cached is not None and (time.monotonic() - cached[0]) < ttl_s:
            return cached[1]

    if dt_hours > 0 and window_hours > 0:
        n_steps = max(1, round(window_hours / dt_hours))
        window_ts = timestamps[:n_steps]
    else:
        window_ts = timestamps
    utc_ts = [
        ts.astimezone(timezone.utc) if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)
        for ts in window_ts
    ]

    try:
        provider = provider_registry.create_weather(
            "OpenMeteo",
            {"latitude": cfg.prediction.latitude, "longitude": cfg.prediction.longitude},
        )
        weather_data = await provider.fetch(utc_ts)
        temp_c = extract_min_temperature_c(
            weather_data.get("temperature_c"),
            dt_hours=dt_hours,
            window_hours=window_hours,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "outdoor_temperature_fallback_failed",
            provider="OpenMeteo",
            error=str(exc),
        )
        return None

    if temp_c is not None:
        if ttl_s > 0:
            _fallback_outdoor_temp_cache[cache_key] = (time.monotonic(), temp_c)
        logger.info(
            "outdoor_temperature_fallback_fetched",
            provider="OpenMeteo",
            outdoor_temperature_c=round(temp_c, 2),
        )
    return temp_c


def soc_limits_pct_for_solver(
    optimizer: LinearOptimizer,
    coordinator: InverterCoordinator,
    *,
    pdata: PredictionData | None = None,
    outdoor_temperature_c: float | None = None,
) -> dict[str, tuple[float, float]]:
    """Resolve each battery's SoC limits.

    Prefers *outdoor_temperature_c*, then the 24-hour minimum outdoor
    temperature from *pdata*'s weather forecast, falling back to the
    inverter's latest reported temperature and finally ``None`` (coldest
    breakpoint).
    """
    from GridPythia.optimization.runner import extract_outdoor_temperature_c  # noqa: PLC0415

    outdoor_temp_c = (
        outdoor_temperature_c
        if outdoor_temperature_c is not None
        else (extract_outdoor_temperature_c(pdata) if pdata is not None else None)
    )
    limits: dict[str, tuple[float, float]] = {}
    for inv in optimizer.inverters:
        if inv.battery is None:
            continue
        if outdoor_temp_c is not None:
            temperature_c: float | None = outdoor_temp_c
        else:
            inverter_state = coordinator.get_state(inv.device_id)
            temperature_c = inverter_state.temperature_c if inverter_state is not None else None
        parameters = inv.battery.parameters
        limits[inv.device_id] = (
            parameters.min_soc_at_temperature(temperature_c),
            parameters.max_soc_at_temperature(temperature_c),
        )
    return limits


def cap_runtime_soc_wh_for_solver(
    optimizer: LinearOptimizer,
    runtime_soc_wh: dict[str, float],
    soc_limits_pct: dict[str, tuple[float, float]] | None = None,
) -> dict[str, float]:
    """Clamp runtime SoC overrides (Wh) to each inverter battery limits.

    Accepts a mapping keyed by inverter device-id and returns a new mapping
    containing only inverters with batteries, clipped to [min_soc_wh, max_soc_wh].
    """
    if not runtime_soc_wh:
        return {}

    capped: dict[str, float] = {}
    for inv in optimizer.inverters:
        if inv.battery is None:
            continue
        raw = runtime_soc_wh.get(inv.device_id)
        if raw is None:
            continue
        min_pct, max_pct = (
            soc_limits_pct[inv.device_id]
            if soc_limits_pct is not None and inv.device_id in soc_limits_pct
            else (inv.battery.min_soc_percentage, inv.battery.max_soc_percentage)
        )
        min_wh = min_pct / 100.0 * inv.battery.capacity_wh
        max_wh = max_pct / 100.0 * inv.battery.capacity_wh
        capped[inv.device_id] = float(np.clip(raw, min_wh, max_wh))
    return capped


# ── Chart builders ────────────────────────────────────────────────────────


def fig_to_dict(fig: Any) -> dict[str, Any]:
    return json.loads(fig.to_json())


def make_prediction_figures(
    pdata: PredictionData,
    forecast_from: datetime | None = None,
    *,
    visible_tabs: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Build Plotly figure dicts for all available prediction channels.

    Returns a ``{tab_id: plotly_json_dict}`` mapping.
    """
    # Lazy imports: plotly is only loaded on the first chart request, not at startup.
    from GridPythia.prediction.plots.electricprice import ElecPricePlotter  # noqa: PLC0415
    from GridPythia.prediction.plots.feedintariff import FeedInTariffPlotter  # noqa: PLC0415
    from GridPythia.prediction.plots.load import LoadPlotter  # noqa: PLC0415
    from GridPythia.prediction.plots.pvforecast import PVForecastPlotter  # noqa: PLC0415
    from GridPythia.prediction.plots.weather import WeatherPlotter  # noqa: PLC0415

    allowed_tabs = set(visible_tabs) if visible_tabs is not None else None
    ts = pdata.timestamps
    figs: dict[str, Any] = {}
    if pdata.electricprice is not None and (
        allowed_tabs is None or "tab-elecprice" in allowed_tabs
    ):
        figs["tab-elecprice"] = fig_to_dict(
            ElecPricePlotter().plot(pdata.electricprice, ts, forecast_from=forecast_from)
        )
    if pdata.feedintariff is not None and (allowed_tabs is None or "tab-feedin" in allowed_tabs):
        figs["tab-feedin"] = fig_to_dict(FeedInTariffPlotter().plot(pdata.feedintariff, ts))
    if allowed_tabs is None or "tab-load" in allowed_tabs:
        figs["tab-load"] = fig_to_dict(
            LoadPlotter().plot(
                pdata.base_load_wh,
                ts,
                appliance_load_by_id=pdata.appliance_load_by_id,
            )
        )
    if pdata.pv_by_inverter and (allowed_tabs is None or "tab-pv" in allowed_tabs):
        figs["tab-pv"] = fig_to_dict(
            PVForecastPlotter().plot(pdata.pv_by_inverter, ts, dt_hours=pdata.dt_hours)
        )
    if pdata.weather_by_channel and (allowed_tabs is None or "tab-weather" in allowed_tabs):
        figs["tab-weather"] = fig_to_dict(WeatherPlotter().plot(pdata.weather_by_channel, ts))
    return figs


def make_prediction_figure_for_tab(
    tab_id: str,
    pdata: PredictionData,
    forecast_from: datetime | None,
) -> dict[str, Any] | None:
    """Build a single prediction chart for lazy tab loading."""
    charts = make_prediction_figures(
        pdata,
        forecast_from,
        visible_tabs=[tab_id],
    )
    return charts.get(tab_id)


def get_or_build_prediction_chart(
    *,
    tab_id: str,
    cfg: AppConfig,
    pdata: PredictionData,
    forecast_from: datetime | None,
    scope: str,
) -> dict[str, Any] | None:
    """Return prediction chart from cache or build/store it."""
    cache_key = f"pred:{scope}:{tab_id}"
    cached = _chart_cache_get(cache_key)
    if cached is not None:
        return cached
    built = make_prediction_figure_for_tab(tab_id, pdata, forecast_from)
    if built is not None:
        _chart_cache_put(cache_key, built)
    return built


def get_or_build_inverter_chart(
    *,
    tab_id: str,
    solution: Any,
    scope: str,
) -> dict[str, Any] | None:
    """Return inverter optimization chart from cache or build/store it."""
    if not tab_id.startswith("tab-inv-"):
        return None
    cache_key = f"opt:{scope}:{tab_id}"
    cached = _chart_cache_get(cache_key)
    if cached is not None:
        return cached

    inv_id = tab_id.removeprefix("tab-inv-")
    from GridPythia.optimization.plots import SolutionPlotter  # noqa: PLC0415

    fig = SolutionPlotter().plot_inverter(solution, inv_id)
    built = fig_to_dict(fig)
    _chart_cache_put(cache_key, built)
    return built


# ── Appliance load helpers ─────────────────────────────────────────────────


def snap_appliance_forecasts_to_grid(
    forecasts: dict[str, list[dict]],
    timestamps: list,
    dt_hours: float,
) -> dict[str, np.ndarray]:
    """Snap raw appliance forecast slots to the prediction time grid.

    For each slot, the nearest prediction timestamp within ``dt_hours / 2`` is
    found via binary search.  Energy (Wh) from slots that fall outside the
    horizon or before *now* is silently dropped.  Multiple slots mapping to the
    same grid point are summed.
    """
    from datetime import timezone as _tz

    if not timestamps:
        return {}

    half_dt_s = dt_hours * 3600.0 / 2.0
    now = datetime.now(tz=_tz.utc)
    ts_epochs = [ts.timestamp() for ts in timestamps]

    result: dict[str, np.ndarray] = {}
    for appliance_id, slots in forecasts.items():
        arr = np.zeros(len(timestamps), dtype=np.float32)
        for slot in slots:
            try:
                t_raw = slot["time"]
                wh = float(slot["load_wh"])
            except (KeyError, TypeError, ValueError):
                continue
            try:
                t = datetime.fromisoformat(t_raw)
            except ValueError:
                continue
            if t.tzinfo is None:
                t = t.replace(tzinfo=_tz.utc)
            else:
                t = t.astimezone(_tz.utc)
            if t < now:
                continue
            t_epoch = t.timestamp()
            idx = bisect.bisect_left(ts_epochs, t_epoch)
            if idx == 0:
                nearest = 0
            elif idx >= len(ts_epochs):
                nearest = len(ts_epochs) - 1
            else:
                nearest = (
                    idx
                    if abs(ts_epochs[idx] - t_epoch) < abs(ts_epochs[idx - 1] - t_epoch)
                    else idx - 1
                )
            if abs(ts_epochs[nearest] - t_epoch) <= half_dt_s:
                arr[nearest] += wh
        result[appliance_id] = arr
    return result


def apply_appliance_loads(pdata: "PredictionData") -> "PredictionData":
    """Return a new :class:`PredictionData` with active appliance forecasts injected.

    When no appliance forecasts are registered the original *pdata* is returned
    unchanged (zero-copy fast path).
    """
    if not state.appliance_forecasts:
        return pdata
    snapped = snap_appliance_forecasts_to_grid(
        state.appliance_forecasts,
        pdata.timestamps,
        pdata.dt_hours,
    )
    snapped = {k: v for k, v in snapped.items() if v.any()}
    if not snapped:
        return pdata
    return PredictionData(
        requested_start=pdata.requested_start,
        timestamps=pdata.timestamps,
        dt_hours=pdata.dt_hours,
        load_wh=pdata.base_load_wh,
        electricprice_eur_wh=pdata.electricprice,
        feedintariff_eur_wh=pdata.feedintariff,
        pv_by_inverter=pdata.pv_by_inverter,
        weather_by_channel=pdata.weather_by_channel,
        appliance_load_by_id=snapped,
    )


# ── Inverter plan serialisation ───────────────────────────────────────────


def inverter_plan_to_response(
    plan: Any,  # InverterPlan – avoid circular import via TYPE_CHECKING
    timestamps: list[datetime],
    *,
    soc_limits: tuple[float, float] | None = None,
) -> InverterPlanResponse:
    """Convert an *InverterPlan* + prediction timestamps into a JSON-serialisable model."""
    steps: list[InverterPlanStep] = []
    for i, ts in enumerate(timestamps):
        if i >= plan.steps:
            break
        steps.append(
            InverterPlanStep(
                timestamp=ts.isoformat(),
                mode=int(plan.modes[i]),
                mode_name=_MODE_NAMES.get(int(plan.modes[i]), "UNKNOWN"),
                charge_ac_wh=float(plan.charge_ac_wh[i]),
                discharge_ac_wh=float(plan.discharge_ac_wh[i]),
                pv_to_ac_wh=float(plan.pv_to_ac_wh[i]),
                pv_to_battery_wh=float(plan.pv_to_battery_wh[i]),
                battery_soc_wh=(
                    float(plan.battery_soc_wh[i]) if plan.battery_soc_wh is not None else None
                ),
            )
        )
    return InverterPlanResponse(
        device_id=plan.device_id,
        steps=steps,
        min_soc_percentage=int(round(soc_limits[0])) if soc_limits is not None else None,
        max_soc_percentage=int(round(soc_limits[1])) if soc_limits is not None else None,
    )


# ── Optimization cycle orchestration ─────────────────────────────────────


async def run_optimization_cycle(
    start: datetime,
    end: datetime,
    cfg: "AppConfig",
    raw_yaml: dict[str, Any],
    *,
    battery_soc_overrides: dict[str, float] | None = None,
    initial_modes_overrides: dict[str, int] | None = None,
    solver_opts_overrides: dict[str, Any] | None = None,
    validate_with_simulation: bool = True,
    include_charts: bool = False,
    include_plans: bool = False,
) -> dict[str, Any]:
    """Orchestrate a full optimization cycle including server-side effects.

    This function is the shared entry point for the HTTP router and the
    scheduler.  Both pass a timezone-aware *start* / *end* pair and receive
    the same serialisable response dict.

    Side effects performed here (in addition to fetch + solve):
    - Applies active appliance forecasts to the prediction data.
    - Checks inverter readiness (raises ``ValueError`` if any inverter is stale).
    - Guards against missing PV forecast data.
    - Builds Plotly chart dicts for the dashboard.
    - Caches the result via :func:`set_cached_solution`.
    - Broadcasts the result over the WebSocket hub.
    - Publishes inverter plans via MQTT (when the gateway is running).

    Args:
        start:  Horizon start (timezone-aware).  Floored to slot by the runner.
        end:    Horizon end (timezone-aware).  Covered by the runner.
        cfg:    Parsed :class:`~GridPythia.config.AppConfig`.
        raw_yaml: Raw YAML dict (needed to rebuild providers on config change).
        battery_soc_overrides:  ``battery_id → %`` SoC overrides from the caller.
        initial_modes_overrides: ``inverter_id → int`` mode overrides from the caller.
        solver_opts_overrides:   HiGHS option overrides merged on top of config defaults.
        validate_with_simulation: Attach simulation parity report to solution.

    Returns:
        Serialisable response dict with keys ``summary``, ``inverter_plans``,
        ``charts``, and ``status``.

    Raises:
        RuntimeError:  Config / provider / optimizer setup failed.
        ValueError:    *start* or *end* are naive, or inverter status is stale.
        Exception:     Prediction fetch or solver error (re-raised as-is).
    """
    # Lazy imports to avoid circular import at module level
    from GridPythia.optimization.runner import (  # noqa: PLC0415
        extract_outdoor_temperature_c,
        run_optimization,
    )
    from GridPythia.prediction.prediction import Prediction  # noqa: PLC0415
    from GridPythia.server.models import OptimizeSummary  # noqa: PLC0415

    dt_hours = float(cfg.prediction.dt_hours)

    setup = get_providers(cfg, raw_yaml)
    if state.vacation_mode:
        setup = _dc_replace(setup, use_vacation_profile=True)
    optimizer = get_optimizer(cfg, setup.terminal_soc_mode)

    # ── Inverter readiness check ──────────────────────────────────────
    ready, missing = state.coordinator.all_optimizable_ready(
        optimizer.inverters,
        now=start,
    )
    if not ready:
        raise ValueError(
            f"Optimization blocked: missing or stale inverter status for {sorted(missing)}"
        )

    # ── Objective ────────────────────────────────────────────────────
    objective = (
        OptimizationObjective.MAXIMIZE_SELF_CONSUMPTION
        if cfg.optimization.solver.objective == "self_consumption"
        else OptimizationObjective.MINIMIZE_COST
    )

    # ── SoC and initial modes ─────────────────────────────────────────
    # Keep raw Wh here; LinearOptimizer._update_runtime_parameters() clamps
    # initial SoC to the weather-resolved [min_soc_wh, max_soc_wh] limits.
    soc_wh = state.coordinator.get_soc_overrides_wh(optimizer.inverters)
    if battery_soc_overrides:
        for inv in optimizer.inverters:
            if inv.battery is None or not inv.parameters.battery_id:
                continue
            bat_id = inv.parameters.battery_id
            if bat_id not in battery_soc_overrides:
                continue
            pct = float(np.clip(float(battery_soc_overrides[bat_id]), 0.0, 100.0))
            soc_wh[inv.device_id] = (pct / 100.0) * float(inv.battery.capacity_wh)

    initial_modes = state.coordinator.get_initial_modes(optimizer.inverters)
    if initial_modes_overrides:
        initial_modes.update(
            {
                inv_id: InverterMode(int(mode))
                for inv_id, mode in initial_modes_overrides.items()
            }
        )

    # ── Solver opts ───────────────────────────────────────────────────
    solver_opts = dict(cfg.optimization.solver.solver_opts)
    if solver_opts_overrides:
        solver_opts.update(solver_opts_overrides)

    logger.info(
        "optimization_cycle_initial_conditions",
        start=start.isoformat(),
        end=end.isoformat(),
        soc_wh={k: round(v, 1) for k, v in soc_wh.items()},
        initial_modes={k: v.name for k, v in initial_modes.items()},
    )

    # ── Core: fetch predictions + solve ──────────────────────────────
    outdoor_temperature_c: float | None = None

    async def _resolve_soc_limits(pdata: PredictionData) -> dict[str, tuple[float, float]]:
        nonlocal outdoor_temperature_c
        temp_c = extract_outdoor_temperature_c(pdata)
        if temp_c is None and _optimizer_uses_temperature_soc_limits(optimizer):
            temp_c = await fetch_fallback_outdoor_temperature_c(
                cfg,
                list(pdata.timestamps),
                dt_hours=pdata.dt_hours,
            )
        outdoor_temperature_c = temp_c
        return soc_limits_pct_for_solver(
            optimizer,
            state.coordinator,
            pdata=pdata,
            outdoor_temperature_c=temp_c,
        )

    prediction = Prediction(setup)
    async with state.get_optimizer_lock():
        result = await run_optimization(
            start=start,
            end=end,
            prediction=prediction,
            optimizer=optimizer,
            dt_hours=dt_hours,
            soc=soc_wh or None,
            soc_limits_resolver=_resolve_soc_limits,
            initial_modes=initial_modes or None,
            solver_opts=solver_opts,
            objective=objective,
            validate_with_simulation=validate_with_simulation,
            pdata_transform=apply_appliance_loads,
        )

    solution = result.solution
    fetch_pdata = result.fetch_pdata
    solver_pdata = result.solver_pdata
    resolved_soc_limits = result.soc_limits

    # ── PV data integrity guard ───────────────────────────────────────
    pv_missing = [
        inv.device_id
        for inv in optimizer.inverters
        if inv.parameters.has_pv and inv.device_id not in solver_pdata.pv_by_inverter
    ]
    if pv_missing:
        raise ValueError(
            f"PV forecast missing for inverter(s) {pv_missing}. "
            "Refusing to optimize without PV data to avoid planning as if there is no solar "
            "generation. Fix the PV provider or wait for the retry task to recover."
        )

    # ── Inverter plans ────────────────────────────────────────────────
    inverter_plans = [
        inverter_plan_to_response(
            plan,
            list(solver_pdata.timestamps),
            soc_limits=resolved_soc_limits.get(plan.device_id),
        )
        for plan in solution.inverter_plans
    ]

    # ── Stitch current-slot step from previous plan when solver skipped it ──
    # Happens when now > slot midpoint (e.g. 14:55 → solver starts at 15:00).
    fetch_start = result.fetch_pdata.timestamps[0]
    if result.solver_start > fetch_start:
        prev_solution = get_cached_solution()
        if prev_solution is not None:
            prev_by_device = {
                p["device_id"]: p["steps"] for p in prev_solution.get("inverter_plans", [])
            }
            stitched = []
            for plan in inverter_plans:
                new_steps = stitch_current_slot_from_previous_plan(
                    [s.model_dump() for s in plan.steps],
                    prev_by_device.get(plan.device_id, []),
                    published_at=fetch_start,
                    dt_hours=dt_hours,
                )
                stitched.append(
                    InverterPlanResponse(
                        device_id=plan.device_id,
                        steps=[InverterPlanStep(**s) for s in new_steps],
                        min_soc_percentage=plan.min_soc_percentage,
                        max_soc_percentage=plan.max_soc_percentage,
                    )
                )
            inverter_plans = stitched
            logger.debug(
                "optimization_stitched_current_slot",
                fetch_start=fetch_start.isoformat(),
                solver_start=result.solver_start.isoformat(),
            )

    # ── Charts ────────────────────────────────────────────────────────
    forecast_from: datetime | None = (
        setup.electricprice.last_real_ts if setup.electricprice is not None else None
    )
    pred_scope = prediction_chart_scope(cfg, fetch_pdata, forecast_from)
    opt_scope = optimization_chart_scope(cfg, fetch_pdata, forecast_from, solution)

    state.latest_prediction_data = fetch_pdata
    state.latest_prediction_forecast_from = forecast_from
    state.latest_prediction_chart_scope = pred_scope
    state.latest_optimization_solution = solution
    state.latest_optimization_optimizer = optimizer
    state.latest_optimization_fetch_pdata = fetch_pdata
    state.latest_optimization_forecast_from = forecast_from
    state.latest_optimization_chart_scope = opt_scope

    charts: dict[str, Any] = {}
    if include_charts:
        from GridPythia.optimization.plots import SolutionPlotter  # noqa: PLC0415

        charts.update(
            make_prediction_figures(
                fetch_pdata,
                forecast_from,
                visible_tabs=visible_prediction_tabs(cfg, raw_yaml),
            )
        )
        plotter = SolutionPlotter()
        for inv in optimizer.inverters:
            charts[f"tab-inv-{inv.device_id}"] = fig_to_dict(
                plotter.plot_inverter(solution, inv.device_id)
            )

    # ── Savings vs. naive baseline ────────────────────────────────────
    pv_total = np.zeros(solver_pdata.steps, dtype=float)
    for arr in solver_pdata.pv_by_inverter.values():
        pv_total += np.asarray(arr, dtype=float)
    load_arr = np.asarray(solver_pdata.load_wh, dtype=float)
    price_arr = (
        np.asarray(solver_pdata.electricprice, dtype=float)
        if solver_pdata.electricprice is not None
        else np.zeros(solver_pdata.steps, dtype=float)
    )
    feedin_arr = (
        np.asarray(solver_pdata.feedintariff, dtype=float)
        if solver_pdata.feedintariff is not None
        else np.zeros(solver_pdata.steps, dtype=float)
    )
    naive_net_cost = float(
        np.sum(np.maximum(0.0, load_arr - pv_total) * price_arr)
        - np.sum(np.maximum(0.0, pv_total - load_arr) * feedin_arr)
    )
    net_cost = solution.result.total_cost - solution.result.total_revenue
    savings = naive_net_cost - net_cost
    parity_ok = solution.parity_report.ok if solution.parity_report is not None else None

    # ── Summary ───────────────────────────────────────────────────────
    summary = OptimizeSummary(
        solver_status=solution.solver_status,
        solve_time_s=round(solution.solve_time_s, 2),
        objective=objective.value,
        total_cost_eur=round(float(solution.result.total_cost), 4),
        total_revenue_eur=round(float(solution.result.total_revenue), 4),
        net_cost_eur=round(float(net_cost), 4),
        naive_net_cost_eur=round(float(naive_net_cost), 4),
        savings_eur=round(float(savings), 4),
        parity_ok=parity_ok,
        solved_at=datetime.now(timezone.utc).isoformat(),
    )
    parity_warn = " ⚠ parity" if parity_ok is False else ""
    status = (
        f"Solved {solution.solve_time_s:.1f}s · {solution.solver_status} · "
        f"naive: {naive_net_cost:.3f} EUR → optimized: {net_cost:.3f} EUR · "
        f"savings: {savings:.3f} EUR{parity_warn}"
    )

    logger.info(
        "optimization_cycle_done",
        solver_status=solution.solver_status,
        solve_time_s=round(solution.solve_time_s, 2),
        savings_eur=round(savings, 3),
        solver_start=result.solver_start.isoformat(),
        solver_steps=solver_pdata.steps,
        outdoor_temperature_c=outdoor_temperature_c,
        soc_limits_pct=resolved_soc_limits,
    )

    response_data: dict[str, Any] = {
        "summary": summary.model_dump(),
        "chart_scope": {
            "prediction": pred_scope,
            "optimization": opt_scope,
        },
        "status": status,
    }
    if include_plans:
        response_data["inverter_plans"] = [p.model_dump() for p in inverter_plans]
    if include_charts:
        response_data["charts"] = charts

    # ── Cache + broadcast + MQTT ──────────────────────────────────────
    set_cached_solution(response_data)

    await state.ws_hub.broadcast(
        {
            "type": "optimization_updated",
            "payload": {
                "summary": response_data["summary"],
                "chart_scope": response_data["chart_scope"],
                "status": response_data["status"],
            },
        }
    )

    if state.mqtt_gateway is not None:
        state.mqtt_gateway.publish_plans(
            [p.model_dump() for p in inverter_plans],
            dt_hours=dt_hours,
        )

    return response_data
