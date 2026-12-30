"""Tests for services helper functions (SoC mapping, appliance load snapping, config)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from GridPythia.config.optimization import BatteryParameters, InverterParameters
from GridPythia.coordination.inverter_coordinator import InverterCoordinator
from GridPythia.optimization.solver import LinearOptimizer
from GridPythia.prediction.base import make_timestamps
from GridPythia.server.services import (
    cap_runtime_soc_wh_for_solver,
    soc_limits_pct_for_solver,
    snap_appliance_forecasts_to_grid,
    soc_overrides_wh_for_solver,
)
from GridPythia.simulation.devices.battery import Battery
from GridPythia.simulation.devices.inverterbase import InverterBase


def _make_inverter_with_battery(
    device_id: str = "inv1",
    battery_id: str = "bat1",
    capacity_wh: float = 5000.0,
    min_soc_pct: float = 10.0,
    max_soc_pct: float = 90.0,
) -> InverterBase:
    bat_params = BatteryParameters(
        device_id=battery_id,
        capacity_wh=capacity_wh,
        initial_soc_percentage=50.0,
        min_soc_percentage=min_soc_pct,
        max_soc_percentage=max_soc_pct,
    )
    bat = Battery(bat_params)
    inv_params = InverterParameters(
        device_id=device_id,
        battery_id=battery_id,
        has_pv=True,
    )
    return InverterBase(inv_params, battery=bat)


class TestSocOverridesWhForSolver:
    def test_empty_overrides_returns_empty(self):
        inv = _make_inverter_with_battery()
        optimizer = MagicMock()
        optimizer.inverters = [inv]
        result = soc_overrides_wh_for_solver(optimizer, {})
        assert result == {}

    def test_maps_battery_pct_to_inverter_wh(self):
        inv = _make_inverter_with_battery(capacity_wh=10000.0)
        optimizer = MagicMock()
        optimizer.inverters = [inv]
        result = soc_overrides_wh_for_solver(optimizer, {"bat1": 75.0})
        assert "inv1" in result
        assert result["inv1"] == pytest.approx(7500.0)

    def test_clamps_to_min_soc(self):
        inv = _make_inverter_with_battery(
            capacity_wh=10000.0, min_soc_pct=20.0
        )
        optimizer = MagicMock()
        optimizer.inverters = [inv]
        result = soc_overrides_wh_for_solver(optimizer, {"bat1": 5.0})
        # Should clamp to min_soc (20%) → 2000 Wh
        assert result["inv1"] == pytest.approx(2000.0)

    def test_clamps_to_max_soc(self):
        inv = _make_inverter_with_battery(
            capacity_wh=10000.0, max_soc_pct=80.0
        )
        optimizer = MagicMock()
        optimizer.inverters = [inv]
        result = soc_overrides_wh_for_solver(optimizer, {"bat1": 95.0})
        # Should clamp to max_soc (80%) → 8000 Wh
        assert result["inv1"] == pytest.approx(8000.0)

    def test_unknown_battery_id_ignored(self):
        inv = _make_inverter_with_battery()
        optimizer = MagicMock()
        optimizer.inverters = [inv]
        result = soc_overrides_wh_for_solver(optimizer, {"unknown_bat": 50.0})
        assert result == {}


class TestCapRuntimeSocWhForSolver:
    def test_empty_input(self):
        optimizer = MagicMock()
        optimizer.inverters = []
        assert cap_runtime_soc_wh_for_solver(optimizer, {}) == {}

    def test_clamps_within_battery_limits(self):
        inv = _make_inverter_with_battery(
            capacity_wh=10000.0, min_soc_pct=10.0, max_soc_pct=90.0
        )
        optimizer = MagicMock()
        optimizer.inverters = [inv]
        # min_soc_wh = 1000, max_soc_wh = 9000
        result = cap_runtime_soc_wh_for_solver(optimizer, {"inv1": 500.0})
        assert result["inv1"] == pytest.approx(1000.0)

        result = cap_runtime_soc_wh_for_solver(optimizer, {"inv1": 9500.0})
        assert result["inv1"] == pytest.approx(9000.0)

    def test_within_bounds_unchanged(self):
        inv = _make_inverter_with_battery(capacity_wh=10000.0)
        optimizer = MagicMock()
        optimizer.inverters = [inv]
        result = cap_runtime_soc_wh_for_solver(optimizer, {"inv1": 5000.0})
        assert result["inv1"] == pytest.approx(5000.0)


def test_temperature_soc_limits_are_resolved_per_inverter():
    inv = _make_inverter_with_battery(
        min_soc_pct={10: 30, 25: 15},
        max_soc_pct={10: 90, 25: 99},
    )
    optimizer = MagicMock()
    optimizer.inverters = [inv]
    coordinator = InverterCoordinator()
    coordinator.update_status("inv1", soc=50, temperature_c=17)

    assert soc_limits_pct_for_solver(optimizer, coordinator) == {"inv1": (23, 94)}


def test_soc_limits_prefers_weather_over_inverter_temperature():
    from GridPythia.prediction.prediction import PredictionData

    inv = _make_inverter_with_battery(
        min_soc_pct={0: 30, 20: 15},
        max_soc_pct={0: 90, 20: 100},
    )
    optimizer = MagicMock()
    optimizer.inverters = [inv]
    coordinator = InverterCoordinator()
    # Inverter reports warm 25 C (self-heating), but outdoor forecast dips to 0 C.
    coordinator.update_status("inv1", soc=50, temperature_c=25)

    ts = make_timestamps(datetime(2026, 1, 15, tzinfo=timezone.utc), 4, 1.0)
    pdata = PredictionData(
        timestamps=ts,
        dt_hours=1.0,
        load_wh=np.zeros(4, dtype=np.float32),
        electricprice_eur_wh=np.zeros(4, dtype=np.float32),
        feedintariff_eur_wh=np.zeros(4, dtype=np.float32),
        pv_by_inverter={},
        weather_by_channel={"temperature_c": np.array([10.0, 0.0, 5.0, 8.0], dtype=np.float32)},
    )

    assert soc_limits_pct_for_solver(optimizer, coordinator, pdata=pdata) == {"inv1": (30, 90)}


def test_inverter_plan_to_response_includes_soc_limits():
    from GridPythia.server.services import inverter_plan_to_response

    plan = MagicMock()
    plan.device_id = "inv1"
    plan.steps = 1
    plan.modes = np.array([0])
    plan.charge_ac_wh = np.array([0.0])
    plan.discharge_ac_wh = np.array([0.0])
    plan.pv_to_ac_wh = np.array([0.0])
    plan.pv_to_battery_wh = np.array([0.0])
    plan.battery_soc_wh = np.array([2500.0])

    ts = make_timestamps(datetime(2026, 1, 15, tzinfo=timezone.utc), 1, 0.25)
    resp_with = inverter_plan_to_response(plan, ts, soc_limits=(30.0, 95.0))
    assert resp_with.min_soc_percentage == 30
    assert resp_with.max_soc_percentage == 95

    resp_without = inverter_plan_to_response(plan, ts)
    assert resp_without.min_soc_percentage is None
    assert resp_without.max_soc_percentage is None


def test_soc_limits_accepts_explicit_outdoor_temperature_override():
    inv = _make_inverter_with_battery(
        min_soc_pct={0: 30, 20: 15},
        max_soc_pct={0: 90, 20: 100},
    )
    optimizer = MagicMock()
    optimizer.inverters = [inv]
    coordinator = InverterCoordinator()
    coordinator.update_status("inv1", soc=50, temperature_c=25)

    assert soc_limits_pct_for_solver(
        optimizer, coordinator, outdoor_temperature_c=0.0
    ) == {"inv1": (30, 90)}


def test_optimizer_uses_temperature_soc_limits():
    from GridPythia.server.services import _optimizer_uses_temperature_soc_limits

    opt_static = MagicMock()
    opt_static.inverters = [_make_inverter_with_battery(min_soc_pct=30, max_soc_pct=100)]
    assert _optimizer_uses_temperature_soc_limits(opt_static) is False

    opt_dynamic = MagicMock()
    opt_dynamic.inverters = [
        _make_inverter_with_battery(min_soc_pct={0: 30, 20: 15}, max_soc_pct=100)
    ]
    assert _optimizer_uses_temperature_soc_limits(opt_dynamic) is True


@pytest.mark.asyncio
async def test_fetch_fallback_outdoor_temperature_caches_and_handles_errors():
    from unittest.mock import AsyncMock

    from GridPythia.config import AppConfig
    from GridPythia.server.services import (
        clear_prediction_cache,
        fetch_fallback_outdoor_temperature_c,
    )

    clear_prediction_cache()
    cfg = AppConfig()
    ts = make_timestamps(datetime(2026, 1, 15, tzinfo=timezone.utc), 4, 1.0)

    mock_provider = MagicMock()
    mock_provider.fetch = AsyncMock(
        return_value={"temperature_c": np.array([4.0, -1.5, 2.0, 3.0], dtype=np.float32)}
    )

    with patch(
        "GridPythia.prediction.registry.provider_registry.create_weather",
        return_value=mock_provider,
    ) as create_weather:
        temp1 = await fetch_fallback_outdoor_temperature_c(cfg, ts, dt_hours=1.0)
        temp2 = await fetch_fallback_outdoor_temperature_c(cfg, ts, dt_hours=1.0)
        assert temp1 == pytest.approx(-1.5)
        assert temp2 == pytest.approx(-1.5)
        assert create_weather.call_count == 1
        assert mock_provider.fetch.call_count == 1

        # Clearing cache triggers a fresh fetch; network errors return None gracefully.
        clear_prediction_cache()
        mock_provider.fetch = AsyncMock(side_effect=RuntimeError("offline"))
        temp3 = await fetch_fallback_outdoor_temperature_c(cfg, ts, dt_hours=1.0)
        assert temp3 is None
        assert create_weather.call_count == 2

    clear_prediction_cache()


def test_runtime_soc_override_uses_temperature_specific_limits():
    inv = _make_inverter_with_battery(capacity_wh=10000.0)
    optimizer = MagicMock()
    optimizer.inverters = [inv]

    result = soc_overrides_wh_for_solver(
        optimizer,
        {"bat1": 10.0},
        soc_limits_pct={"inv1": (30, 90)},
    )

    assert result["inv1"] == pytest.approx(3000.0)


class TestSnapApplianceForecastsToGrid:
    def test_empty_forecasts(self):
        ts = make_timestamps(datetime(2026, 5, 30, tzinfo=timezone.utc), 24, 0.25)
        result = snap_appliance_forecasts_to_grid({}, ts, 0.25)
        assert result == {}

    def test_empty_timestamps(self):
        forecasts = {"dev1": [{"time": "2026-05-30T10:00:00+00:00", "load_wh": 100}]}
        result = snap_appliance_forecasts_to_grid(forecasts, [], 0.25)
        assert result == {}

    def test_valid_slots_snapped_to_grid(self):
        # Future start so the slots are not dropped as "in the past".
        start = (datetime.now(tz=timezone.utc) + timedelta(days=1)).replace(
            minute=0, second=0, microsecond=0
        )
        ts = make_timestamps(start, 2, 0.25)
        forecasts = {
            "washer": [
                {"time": ts[0].isoformat(), "load_wh": 100.0},
                {"time": ts[1].isoformat(), "load_wh": 200.0},
            ]
        }
        result = snap_appliance_forecasts_to_grid(forecasts, ts, 0.25)
        assert "washer" in result
        assert result["washer"][0] == pytest.approx(100.0)
        assert result["washer"][1] == pytest.approx(200.0)

    def test_malformed_slot_skipped(self):
        start = (datetime.now(tz=timezone.utc) + timedelta(days=1)).replace(
            minute=0, second=0, microsecond=0
        )
        ts = make_timestamps(start, 1, 0.25)
        forecasts = {
            "dev": [
                {"time": ts[0].isoformat(), "load_wh": 50.0},
                {"load_wh": 100.0},  # missing time
                {"time": "bad-iso", "load_wh": 100.0},  # bad time
            ]
        }
        result = snap_appliance_forecasts_to_grid(forecasts, ts, 0.25)
        assert "dev" in result
        assert result["dev"][0] == pytest.approx(50.0)

    def test_past_slots_dropped(self):
        """Slots before 'now' should be silently dropped."""
        start = datetime(2026, 5, 30, 10, 0, tzinfo=timezone.utc)
        ts = make_timestamps(start, 1, 0.25)
        past_time = (datetime.now(tz=timezone.utc) - timedelta(hours=2)).isoformat()
        forecasts = {
            "dev": [
                {"time": past_time, "load_wh": 100.0},
            ]
        }
        result = snap_appliance_forecasts_to_grid(forecasts, ts, 0.25)
        # Either empty dict or array of zeros
        if "dev" in result:
            assert float(np.sum(result["dev"])) == 0.0
