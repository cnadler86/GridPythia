"""GET /api/config – return all UI bootstrap data."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ValidationError

import GridPythia.server.state as state
from GridPythia.config.optimization import resolve_soc_limit
from GridPythia.config.server import UpdateMode
from GridPythia.server import services
from GridPythia.server.models import (
    AppConfigResponse,
    BackendStatusResponse,
    BatteryInfo,
    ConfigValidateResponse,
    FullConfigResponse,
    FullConfigUpdateRequest,
    FullConfigUpdateResponse,
    InverterInfo,
    UpdateRunResponse,
    UpdateStatusResponse,
)

router = APIRouter(tags=["config"])


class MqttStatusResponse(BaseModel):
    enabled: bool
    connected: bool


@router.get("/backend/status", response_model=BackendStatusResponse)
async def get_backend_status() -> BackendStatusResponse:
    """Return a lightweight backend liveness status for the dashboard."""
    return BackendStatusResponse(
        healthy=True,
        server_time=datetime.now(timezone.utc).isoformat(),
    )


@router.get("/mqtt/status", response_model=MqttStatusResponse)
async def get_mqtt_status() -> MqttStatusResponse:
    """Return current MQTT broker connection state."""
    try:
        cfg, _ = services.load_config()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Config error: {exc}") from exc
    return MqttStatusResponse(enabled=cfg.server.mqtt.enabled, connected=state.mqtt_connected)


@router.get("/config", response_model=AppConfigResponse)
async def get_app_config() -> AppConfigResponse:
    """Return all UI configuration needed to render the frontend.

    Called once on page load so the browser can build battery SoC inputs,
    inverter info badges and tab navigation dynamically.
    """
    try:
        cfg, raw_yaml = services.load_config()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Config error: {exc}") from exc

    batteries = [
        BatteryInfo(
            device_id=b.device_id,
            min_soc_percentage=resolve_soc_limit(b.min_soc_percentage),
            max_soc_percentage=resolve_soc_limit(b.max_soc_percentage),
            initial_soc_percentage=b.initial_soc_percentage,
            capacity_wh=float(b.capacity_wh),
        )
        for b in cfg.optimization.batteries
    ]
    inverters = [
        InverterInfo(
            device_id=inv.device_id,
            has_pv=inv.has_pv,
            battery_id=inv.battery_id or None,
            max_ac_output_power_w=float(inv.max_ac_output_power_w),
            max_ac_charge_power_w=float(inv.max_ac_charge_power_w),
            zero_feed_in=inv.zero_feed_in,
        )
        for inv in cfg.optimization.inverters
    ]
    pred_tabs = services.visible_prediction_tabs(cfg, raw_yaml)

    return AppConfigResponse(
        batteries=batteries,
        inverters=inverters,
        visible_prediction_tabs=pred_tabs,
        horizon_h=float(cfg.prediction.horizon),
        dt_min=int(cfg.prediction.dt_hours * 60),
        objective=cfg.optimization.solver.objective,
        optimization_interval_min=cfg.server.scheduler.optimization_interval_minutes,
        inverter_status_max_age_s=cfg.server.inverter_status_max_age_s,
        mqtt_enabled=cfg.server.mqtt.enabled,
        server_timezone=cfg.server.timezone,
    )


def _format_validation_error(exc: Exception) -> str:
    """Format Pydantic or semantic validation errors into a readable detail string."""
    if isinstance(exc, ValidationError):
        parts = []
        for err in exc.errors():
            loc = ".".join(str(item) for item in err.get("loc", ()))
            msg = err.get("msg", "Invalid value")
            parts.append(f"{loc}: {msg}" if loc else msg)
        return "; ".join(parts)
    return str(exc)


@router.get("/config/full", response_model=FullConfigResponse)
async def get_full_config() -> FullConfigResponse:
    """Return the complete redacted configuration and YAML preview."""
    try:
        cfg, raw_yaml = services.load_config()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Config error: {exc}") from exc
    return FullConfigResponse(**services.serialize_full_config(cfg, raw_yaml))


@router.post("/config/validate", response_model=ConfigValidateResponse)
async def validate_full_config(req: FullConfigUpdateRequest) -> ConfigValidateResponse:
    """Validate a candidate full configuration without writing to disk."""
    import yaml

    old_cfg = None
    if state.config_path.exists():
        try:
            old_cfg, _ = services.load_config()
        except Exception:
            old_cfg = None

    try:
        new_cfg, _ = services.validate_config_update(req, old_cfg=old_cfg)
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=_format_validation_error(exc)) from exc

    yaml_preview = yaml.safe_dump(
        services._prepare_yaml_dict(
            new_cfg,
            weather_enabled=req.weather_enabled,
            redact_secrets=True,
        ),
        sort_keys=False,
        allow_unicode=True,
    )
    return ConfigValidateResponse(valid=True, yaml_preview=yaml_preview)


@router.put("/config/full", response_model=FullConfigUpdateResponse)
async def update_full_config(req: FullConfigUpdateRequest) -> FullConfigUpdateResponse:
    """Validate, atomically persist, and hot-reload ``config.yaml``."""
    try:
        result = services.save_full_config(req)
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=_format_validation_error(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save config: {exc}") from exc

    await state.ws_hub.broadcast(
        {
            "type": "config_updated",
            "payload": {
                "restart_required": result["restart_required"],
                "restart_fields": result["restart_fields"],
            },
        }
    )
    return FullConfigUpdateResponse(**result)


@router.get("/update/status", response_model=UpdateStatusResponse)
async def get_update_status() -> UpdateStatusResponse:
    """Return current auto-update configuration and execution status."""
    try:
        cfg, _ = services.load_config()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Config error: {exc}") from exc

    upd = cfg.server.update
    last_check = (
        state.auto_updater._last_check_date.isoformat()
        if state.auto_updater is not None and state.auto_updater._last_check_date is not None
        else None
    )
    return UpdateStatusResponse(
        mode=upd.mode.value,
        branch=upd.branch,
        remote=upd.remote,
        in_progress=state.update_in_progress,
        last_check_date=last_check,
    )


@router.post("/update/run", response_model=UpdateRunResponse)
async def run_update_now() -> UpdateRunResponse:
    """Trigger a manual update check immediately, bypassing the daily rate limit."""
    lock = state.get_update_lock()
    if lock.locked():
        raise HTTPException(status_code=409, detail="Update check already in progress")

    try:
        cfg, _ = services.load_config()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Config error: {exc}") from exc

    upd = cfg.server.update
    if upd.mode is UpdateMode.OFF:
        return UpdateRunResponse(
            status="disabled",
            updated=False,
            restarting=False,
            ref=None,
            mode=upd.mode.value,
            branch=upd.branch,
            message="Auto-update mode is 'off'. Switch to 'master' or 'release' and save first.",
        )

    async with lock:
        state.update_in_progress = True
        try:
            updater = state.auto_updater
            if (
                updater is None
                or updater.mode != upd.mode
                or updater._branch != upd.branch
                or updater._remote != upd.remote
            ):
                from GridPythia.services.updater import AutoUpdater  # noqa: PLC0415

                updater = AutoUpdater(
                    mode=upd.mode,
                    branch=upd.branch,
                    remote=upd.remote,
                )
                state.auto_updater = updater

            result = await updater.run_update(force=True, defer_restart_s=1.5)
            return UpdateRunResponse(**result)
        finally:
            state.update_in_progress = False
