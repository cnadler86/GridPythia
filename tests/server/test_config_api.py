"""Tests for full config API endpoints, validation, secrets, and /config route."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from fastapi import HTTPException
from fastapi.responses import FileResponse

import GridPythia.server.state as state
from GridPythia.server import create_app, services
from GridPythia.server.models import FullConfigUpdateRequest, VacationModeRequest
from GridPythia.server.routers import config as config_router
from GridPythia.server.routers import vacation as vacation_router


@pytest.fixture()
def cfg_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cfg_path = tmp_path / "config.yaml"
    initial = {
        "prediction": {
            "latitude": 47.99545,
            "longitude": 7.83355,
            "horizon": 48.0,
            "dt_hours": 0.25,
            "electricprice": {
                "provider": "Fixed",
                "charges_kwh": 0.30,
                "vat_rate": 0.19,
            },
            "feedintariff": {
                "provider": "Fixed",
                "tariff_kwh": 0.08,
            },
            "load": {
                "provider": "ProfileCSV",
                "path": "profiles.csv",
                "country": "DE",
                "subdivision": "BW",
                "vacation_percentile": 5.0,
            },
            "pvforecast": {
                "provider": "OpenMeteo",
                "plane": {
                    "inverter_id": "SF800Pro",
                    "peak_kw": 0.8,
                    "tilt": 35.0,
                    "azimuth": 180.0,
                    "loss_pct": 5.0,
                    "userhorizon": [],
                },
                "openmeteo": {
                    "damping_morning": 1.0,
                    "damping_evening": 0.5,
                    "partial_shading": False,
                    "api_key": "secret-om-key",
                    "weather_model": "",
                },
            },
        },
        "optimization": {
            "solver": {
                "provider": "highs",
                "objective": "cost",
                "solver_opts": {"time_limit": 30},
            },
            "batteries": [
                {
                    "device_id": "AB2000X",
                    "capacity_wh": 1920,
                    "charging_efficiency": 0.98,
                    "discharging_efficiency": 0.98,
                    "max_charge_power_w": 1000,
                    "max_discharge_power_w": 800,
                    "initial_soc_percentage": 50,
                    "min_soc_percentage": {0: 35, 20: 15},
                    "max_soc_percentage": 99,
                }
            ],
            "inverters": [
                {
                    "device_id": "SF800Pro",
                    "battery_id": "AB2000X",
                    "has_pv": True,
                    "min_ac_output_power_w": 0,
                    "max_ac_output_power_w": 800,
                    "max_ac_charge_power_w": 1000,
                    "dc_to_ac_efficiency": 0.96,
                    "ac_to_dc_efficiency": 0.96,
                    "zero_feed_in": True,
                    "mode_switch_cost": 0.005,
                    "active_inverter_consumption_w": 10,
                }
            ],
        },
        "server": {
            "timezone": "Europe/Berlin",
            "bind_host": "127.0.0.1",
            "bind_port": 8080,
            "inverter_status_max_age_s": 300.0,
            "mqtt": {
                "enabled": False,
                "broker": "mqtt://localhost:1883",
                "client_id": "gridpythia",
                "username": "user1",
                "password": "super-secret-password",
                "topic_prefix": "gridpythia",
            },
            "scheduler": {
                "optimization_interval_minutes": 15,
                "dispatch_buffer_seconds": 5.0,
                "dispatch_buffer_max_seconds": 30.0,
            },
            "update": {
                "mode": "off",
                "branch": "master",
                "remote": "origin",
            },
        },
    }
    cfg_path.write_text(yaml.safe_dump(initial, sort_keys=False), encoding="utf-8")

    monkeypatch.setattr(state, "config_path", cfg_path)
    monkeypatch.setattr(state, "config_cache", None)
    monkeypatch.setattr(state, "config_cache_raw", None)
    monkeypatch.setattr(state, "config_cache_mtime", -1.0)
    monkeypatch.setattr(state, "providers", None)
    monkeypatch.setattr(state, "optimizer", None)
    monkeypatch.setattr(state, "auto_updater", None)
    monkeypatch.setattr(state, "vacation_mode", False)
    return cfg_path


@pytest.mark.asyncio
async def test_app_registers_config_route(cfg_env: Path) -> None:
    app = create_app(cfg_env)
    route = next(r for r in app.routes if getattr(r, "path", None) == "/config")
    resp = await route.endpoint()
    assert isinstance(resp, FileResponse)
    assert Path(resp.path).name == "config.html"
    assert Path(resp.path).exists()


@pytest.mark.asyncio
async def test_get_full_config_redacts_secrets(cfg_env: Path) -> None:
    data = (await config_router.get_full_config()).model_dump()

    assert data["has_mqtt_password"] is True
    assert data["has_openmeteo_api_key"] is True
    assert data["weather_enabled"] is False
    assert data["config"]["server"]["mqtt"]["password"] == ""
    assert data["config"]["prediction"]["pvforecast"]["openmeteo"]["api_key"] == ""
    assert "super-secret-password" not in data["yaml_preview"]
    assert "secret-om-key" not in data["yaml_preview"]
    assert "********" in data["yaml_preview"]
    assert data["config"]["optimization"]["batteries"][0]["min_soc_percentage"] == {
        0: 35,
        20: 15,
    }


@pytest.mark.asyncio
async def test_validate_does_not_write_to_disk(cfg_env: Path) -> None:
    original = cfg_env.read_text(encoding="utf-8")
    current = (await config_router.get_full_config()).model_dump()
    req = FullConfigUpdateRequest(
        config={
            **current["config"],
            "prediction": {**current["config"]["prediction"], "horizon": 24.0},
        },
        weather_enabled=current["weather_enabled"],
        keep_mqtt_password=True,
        keep_openmeteo_api_key=True,
    )

    resp = await config_router.validate_full_config(req)
    assert resp.valid is True
    assert "horizon: 24.0" in resp.yaml_preview
    assert cfg_env.read_text(encoding="utf-8") == original


@pytest.mark.asyncio
async def test_save_preserves_secrets_and_hot_reloads(cfg_env: Path) -> None:
    current = (await config_router.get_full_config()).model_dump()
    payload = current["config"]
    payload["prediction"]["horizon"] = 36.0
    payload["optimization"]["solver"]["objective"] = "self_consumption"
    payload["prediction"]["weather"] = {"provider": "BrightSky", "cache_ttl_hours": 1.0}
    payload["server"]["update"]["mode"] = "release"

    req = FullConfigUpdateRequest(
        config=payload,
        weather_enabled=True,
        keep_mqtt_password=True,
        keep_openmeteo_api_key=True,
    )
    body = (await config_router.update_full_config(req)).model_dump()
    assert body["status"] == "ok"
    assert body["restart_required"] is False
    assert body["weather_enabled"] is True

    # Ensure YAML on disk has no Python enum tags and kept existing secrets.
    raw_text = cfg_env.read_text(encoding="utf-8")
    assert "!!python" not in raw_text
    disk = yaml.safe_load(raw_text)
    assert disk["server"]["mqtt"]["password"] == "super-secret-password"
    assert disk["prediction"]["pvforecast"]["openmeteo"]["api_key"] == "secret-om-key"
    assert disk["server"]["update"]["mode"] == "release"
    assert disk["prediction"]["weather"]["provider"] == "BrightSky"
    assert disk["optimization"]["batteries"][0]["min_soc_percentage"] == {0: 35, 20: 15}
    assert state.auto_updater is not None

    # Bootstrap endpoint reflects hot-reloaded config immediately.
    boot = await config_router.get_app_config()
    assert boot.horizon_h == 36.0
    assert boot.objective == "self_consumption"
    assert "tab-weather" in boot.visible_prediction_tabs


@pytest.mark.asyncio
async def test_save_can_clear_secrets_and_detects_restart_fields(cfg_env: Path) -> None:
    current = (await config_router.get_full_config()).model_dump()
    payload = current["config"]
    payload["server"]["bind_port"] = 9090

    req = FullConfigUpdateRequest(
        config=payload,
        weather_enabled=False,
        keep_mqtt_password=False,
        keep_openmeteo_api_key=False,
    )
    body = (await config_router.update_full_config(req)).model_dump()
    assert body["restart_required"] is True
    assert "server.bind_port" in body["restart_fields"]
    assert body["has_mqtt_password"] is False
    assert body["has_openmeteo_api_key"] is False

    disk = yaml.safe_load(cfg_env.read_text(encoding="utf-8"))
    assert disk["server"]["mqtt"]["password"] == ""
    assert disk["prediction"]["pvforecast"]["openmeteo"]["api_key"] == ""
    assert "weather" not in disk["prediction"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mutator",
    [
        lambda c: c["server"]["scheduler"].__setitem__("optimization_interval_minutes", 7),
        lambda c: c["server"].__setitem__("timezone", "Invalid/Zone"),
        lambda c: c["optimization"]["inverters"][0].__setitem__("battery_id", "missing"),
        lambda c: c["optimization"]["batteries"][0].__setitem__("min_soc_percentage", 95)
        or c["optimization"]["batteries"][0].__setitem__("max_soc_percentage", 50),
        lambda c: c["optimization"]["batteries"].append(
            dict(c["optimization"]["batteries"][0])
        ),
        lambda c: c["server"]["scheduler"].__setitem__("dispatch_buffer_seconds", 25)
        or c["server"]["scheduler"].__setitem__("dispatch_buffer_max_seconds", 10),
    ],
)
async def test_validation_rejects_invalid_configs(cfg_env: Path, mutator) -> None:
    current = (await config_router.get_full_config()).model_dump()
    mutator(current["config"])
    req = FullConfigUpdateRequest(config=current["config"])

    with pytest.raises(HTTPException) as exc_info:
        await config_router.update_full_config(req)
    assert exc_info.value.status_code == 422


@pytest.mark.asyncio
async def test_vacation_mode_round_trip(cfg_env: Path) -> None:
    res1 = await vacation_router.set_vacation_mode(VacationModeRequest(enabled=True))
    assert res1.enabled is True

    res2 = await vacation_router.get_vacation_mode()
    assert res2.enabled is True


def test_services_load_config_still_works(cfg_env: Path) -> None:
    cfg, raw = services.load_config()
    assert cfg.prediction.horizon == 48.0
    assert "weather" not in raw["prediction"]


@pytest.mark.asyncio
async def test_update_status_and_disabled_run(cfg_env: Path) -> None:
    status = await config_router.get_update_status()
    assert status.mode == "off"
    assert status.branch == "master"
    assert status.remote == "origin"
    assert status.in_progress is False

    res = await config_router.run_update_now()
    assert res.status == "disabled"
    assert res.updated is False
    assert res.restarting is False


@pytest.mark.asyncio
async def test_update_run_up_to_date_and_rate_limit(
    cfg_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from GridPythia.config.server import UpdateMode
    from GridPythia.services.updater import AutoUpdater

    current = (await config_router.get_full_config()).model_dump()
    current["config"]["server"]["update"]["mode"] = "master"
    await config_router.update_full_config(FullConfigUpdateRequest(config=current["config"]))

    updater = AutoUpdater(mode=UpdateMode.MASTER, branch="master", remote="origin")
    monkeypatch.setattr(updater, "_get_repo", lambda: object())
    monkeypatch.setattr(updater, "_do_fetch", lambda _repo: None)
    monkeypatch.setattr(updater, "_is_on_expected_branch", lambda _repo: True)
    monkeypatch.setattr(updater, "_detect_update", lambda _repo: (False, ""))
    monkeypatch.setattr(state, "auto_updater", updater)

    # First scheduled check runs and records today's date
    assert await updater.check_and_update() is False
    # Second scheduled check on same day is rate-limited
    rl = await updater.run_update(force=False)
    assert rl["status"] == "rate_limited"

    # Manual trigger bypasses the daily rate limit
    manual = await config_router.run_update_now()
    assert manual.status == "up_to_date"
    assert manual.updated is False
    assert manual.restarting is False


@pytest.mark.asyncio
async def test_update_run_applies_and_defers_restart(
    cfg_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from GridPythia.config.server import UpdateMode
    from GridPythia.services.updater import AutoUpdater

    current = (await config_router.get_full_config()).model_dump()
    current["config"]["server"]["update"]["mode"] = "master"
    await config_router.update_full_config(FullConfigUpdateRequest(config=current["config"]))

    updater = AutoUpdater(mode=UpdateMode.MASTER, branch="master", remote="origin")
    applied_refs: list[str] = []
    synced = []
    scheduled: list[float] = []

    monkeypatch.setattr(updater, "_get_repo", lambda: object())
    monkeypatch.setattr(updater, "_do_fetch", lambda _repo: None)
    monkeypatch.setattr(updater, "_is_on_expected_branch", lambda _repo: True)
    monkeypatch.setattr(updater, "_detect_update", lambda _repo: (True, "origin/master"))
    monkeypatch.setattr(updater, "_apply_update", lambda _repo, ref: applied_refs.append(ref))
    monkeypatch.setattr(updater, "_sync_dependencies", lambda: (synced.append(True) or True))
    monkeypatch.setattr(updater, "_request_restart", lambda: None)

    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "call_later", lambda delay, _cb: scheduled.append(delay))
    monkeypatch.setattr(state, "auto_updater", updater)

    res = await config_router.run_update_now()
    assert res.status == "updating"
    assert res.updated is True
    assert res.restarting is True
    assert res.ref == "origin/master"
    assert applied_refs == ["origin/master"]
    assert synced == [True]
    assert scheduled == [1.5]
    assert state.update_in_progress is False


def test_app_css_enforces_hidden_attribute() -> None:
    """Shared stylesheet must keep HTML [hidden] elements hidden over display utilities."""
    css_path = Path(__file__).resolve().parents[2] / "GridPythia" / "server" / "static" / "styles" / "app.css"
    css = css_path.read_text(encoding="utf-8")
    assert '[hidden]:not([hidden="until-found"])' in css
    assert "display: none !important;" in css
