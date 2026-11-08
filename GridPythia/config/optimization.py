"""Pydantic configuration models for optimization-related settings."""

from __future__ import annotations

import uuid
from math import isfinite
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

SocLimit = int | dict[float, int]


def resolve_soc_limit(limit: SocLimit, temperature_c: float | None = None) -> int:
    """Resolve a fixed SoC limit or interpolate a temperature lookup table."""
    if isinstance(limit, int):
        return limit

    points = sorted(limit.items())
    if temperature_c is None or temperature_c <= points[0][0]:
        return points[0][1]
    if temperature_c >= points[-1][0]:
        return points[-1][1]

    for (lower_temp, lower_soc), (upper_temp, upper_soc) in zip(
        points,
        points[1:],
        strict=False,
    ):
        if lower_temp <= temperature_c <= upper_temp:
            fraction = (temperature_c - lower_temp) / (upper_temp - lower_temp)
            return round(lower_soc + fraction * (upper_soc - lower_soc))

    raise ValueError(f"Unable to resolve SoC limit at {temperature_c}°C")


def _soc_limit_temperatures(*limits: SocLimit) -> list[float | None]:
    temperatures = sorted(
        {temperature for limit in limits if isinstance(limit, dict) for temperature in limit}
    )
    return temperatures or [None]


class BatteryParameters(BaseModel):
    """Battery configuration parameters (Pydantic v2, frozen)."""

    model_config = {"frozen": True}

    device_id: str = Field(
        default_factory=lambda: f"battery_{uuid.uuid4().hex[:8]}",
        description="Unique battery identifier",
    )
    capacity_wh: int = Field(default=8000, gt=0, description="Battery capacity in Wh")
    charging_efficiency: float = Field(
        default=0.98, gt=0.0, le=1.0, description="Charging efficiency (0, 1]"
    )
    discharging_efficiency: float = Field(
        default=0.98, gt=0.0, le=1.0, description="Discharging efficiency (0, 1]"
    )
    max_charge_power_w: float = Field(default=5000, ge=0.0, description="Max charge power in W")
    max_discharge_power_w: float = Field(
        default=5000, ge=0.0, description="Max discharge power in W"
    )
    initial_soc_percentage: int = Field(default=50, ge=0, le=100, description="Initial SoC in %")
    min_soc_percentage: SocLimit = Field(
        default=0,
        description="Minimum SoC in %; optionally a temperature (°C) to SoC lookup table",
    )
    max_soc_percentage: SocLimit = Field(
        default=100,
        description="Maximum SoC in %; optionally a temperature (°C) to SoC lookup table",
    )
    terminal_soc_target_percentage: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Optional end-of-horizon battery SoC target in percent",
    )
    terminal_soc_penalty_eur_per_percentage_point: float = Field(
        default=0.0,
        ge=0.0,
        description="Cost objective penalty in EUR per terminal SoC percentage point",
    )

    @field_validator("min_soc_percentage", "max_soc_percentage", mode="after")
    @classmethod
    def validate_soc_limit(cls, v: SocLimit, info) -> SocLimit:
        """Validate percentage values and temperature breakpoints."""
        values = [v] if isinstance(v, int) else list(v.values())
        if not values or any(not 0 <= value <= 100 for value in values):
            raise ValueError(f"{info.field_name} values must be within [0, 100]")
        if isinstance(v, dict) and any(not isfinite(temp) for temp in v):
            raise ValueError(f"{info.field_name} temperatures must be finite")
        return v

    @model_validator(mode="after")
    def validate_soc_range(self) -> BatteryParameters:
        """Ensure configured minimum and maximum limits never cross."""
        breakpoints = _soc_limit_temperatures(
            self.min_soc_percentage,
            self.max_soc_percentage,
        )
        if any(
            self.min_soc_at_temperature(temp) > self.max_soc_at_temperature(temp)
            for temp in breakpoints
        ):
            raise ValueError("min_soc_percentage cannot exceed max_soc_percentage")
        return self

    @field_validator("initial_soc_percentage", mode="after")
    @classmethod
    def validate_initial_soc(cls, v: int, info) -> int:
        """Clamp initial_soc to [min_soc, max_soc]."""
        min_soc = resolve_soc_limit(info.data.get("min_soc_percentage", 0))
        max_soc = resolve_soc_limit(info.data.get("max_soc_percentage", 100))
        return min(max(v, min_soc), max_soc)

    @field_validator("terminal_soc_target_percentage", mode="after")
    @classmethod
    def validate_terminal_soc_target(cls, v: float | None, info) -> float | None:
        """Ensure the terminal target is inside the configured operating SoC range."""
        if v is None:
            return None
        min_limit = info.data.get("min_soc_percentage", 0)
        max_limit = info.data.get("max_soc_percentage", 100)
        if any(
            not resolve_soc_limit(min_limit, temperature)
            <= v
            <= resolve_soc_limit(max_limit, temperature)
            for temperature in _soc_limit_temperatures(min_limit, max_limit)
        ):
            raise ValueError("terminal_soc_target_percentage must be within min_soc and max_soc")
        return v

    def min_soc_at_temperature(self, temperature_c: float | None = None) -> int:
        """Return the configured minimum SoC limit for a battery temperature."""
        return resolve_soc_limit(self.min_soc_percentage, temperature_c)

    def max_soc_at_temperature(self, temperature_c: float | None = None) -> int:
        """Return the configured maximum SoC limit for a battery temperature."""
        return resolve_soc_limit(self.max_soc_percentage, temperature_c)

    @field_validator("terminal_soc_penalty_eur_per_percentage_point", mode="after")
    @classmethod
    def validate_terminal_soc_penalty(cls, v: float, info) -> float:
        """Require a target whenever a terminal SoC penalty is configured."""
        if v > 0.0 and info.data.get("terminal_soc_target_percentage") is None:
            raise ValueError(
                "terminal_soc_target_percentage is required when the terminal SoC penalty is set"
            )
        return v


class InverterParameters(BaseModel):
    """Inverter device configuration (Pydantic v2, frozen)."""

    model_config = {"frozen": True}

    device_id: str = Field(
        default_factory=lambda: f"inverter_{uuid.uuid4().hex[:8]}",
        description="Unique inverter identifier",
    )
    battery_id: Optional[str] = Field(
        default=None, description="Associated battery device_id (if any)"
    )
    has_pv: bool = Field(
        default=True, description="Whether a PV plane is attached to this inverter"
    )
    min_ac_output_power_w: float = Field(
        default=0.0, ge=0.0, description="Min AC output (to grid) in W"
    )
    max_ac_output_power_w: float = Field(
        default=5000, ge=0.0, description="Max AC output (to grid) in W"
    )
    max_ac_charge_power_w: float = Field(
        default=0.0, ge=0.0, description="Max AC charge (from grid) in W"
    )
    dc_to_ac_efficiency: float = Field(
        default=0.96, ge=0.0, le=1.0, description="DC->AC efficiency [0, 1]"
    )
    ac_to_dc_efficiency: float = Field(
        default=0.96, ge=0.0, le=1.0, description="AC->DC efficiency [0, 1]"
    )
    zero_feed_in: bool = Field(default=True, description="Enable zero-feed-in mode")
    mode_switch_cost: float = Field(
        default=0.005, ge=0.0, description="Cost (EUR) per inverter mode change (wear cost)"
    )
    active_inverter_consumption_w: float = Field(
        default=10.0, ge=0.0, description="Inverter consumption when active (W)"
    )


class OptimizationSolverConfig(BaseModel):
    """Optimizer objective and solver-wide settings."""

    provider: Literal["highs", "blackbox"] = "highs"
    objective: Literal["cost", "self_consumption"] = "cost"
    solver_opts: dict[str, Any] = Field(default_factory=dict)

    @field_validator("solver_opts", mode="before")
    @classmethod
    def _normalize_solver_opts(cls, v: Any) -> dict[str, Any]:
        if v is None:
            return {}
        if isinstance(v, dict):
            return v
        raise TypeError("solver_opts must be a mapping")


class OptimizationConfig(BaseModel):
    """Top-level optimization section from config.yaml."""

    solver: OptimizationSolverConfig = Field(default_factory=OptimizationSolverConfig)
    batteries: list[BatteryParameters] = Field(default_factory=list)
    inverters: list[InverterParameters] = Field(default_factory=list)
