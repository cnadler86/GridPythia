import pytest
from pydantic import ValidationError

from GridPythia.config.optimization import (
    BatteryParameters,
    OptimizationConfig,
    resolve_soc_limit,
)


def test_solver_config_defaults_to_highs_provider() -> None:
    cfg = OptimizationConfig.model_validate({})
    assert cfg.solver.provider == "highs"
    assert cfg.solver.objective == "cost"
    assert isinstance(cfg.solver.solver_opts, dict)
    assert cfg.solver.solver_opts == {}


def test_solver_config_accepts_solver_opts_mapping() -> None:
    cfg = OptimizationConfig.model_validate(
        {
            "solver": {
                "provider": "highs",
                "objective": "cost",
                "solver_opts": {
                    "time_limit": 45,
                    "mip_rel_gap": 0.03,
                    "presolve": "on",
                },
            }
        }
    )
    assert cfg.solver.provider == "highs"
    assert cfg.solver.solver_opts["time_limit"] == 45
    assert cfg.solver.solver_opts["mip_rel_gap"] == 0.03


def test_terminal_soc_configuration_defaults_disabled() -> None:
    battery = BatteryParameters()

    assert battery.terminal_soc_target_percentage is None
    assert battery.terminal_soc_penalty_eur_per_percentage_point == 0.0


def test_terminal_soc_penalty_requires_target_in_operating_range() -> None:
    with pytest.raises(ValidationError, match="terminal_soc_target_percentage is required"):
        BatteryParameters(terminal_soc_penalty_eur_per_percentage_point=0.01)
    with pytest.raises(ValidationError, match="within min_soc and max_soc"):
        BatteryParameters(
            min_soc_percentage=20,
            max_soc_percentage=90,
            terminal_soc_target_percentage=10,
        )


def test_temperature_soc_limits_interpolate_and_clamp_endpoints() -> None:
    battery = BatteryParameters(min_soc_percentage={10: 30, 25: 15})

    assert battery.min_soc_at_temperature(0) == 30
    assert battery.min_soc_at_temperature(10) == 30
    assert battery.min_soc_at_temperature(17) == 23
    assert battery.min_soc_at_temperature(25) == 15
    assert battery.min_soc_at_temperature(30) == 15
    assert battery.min_soc_at_temperature() == 30


def test_temperature_soc_lookup_supports_more_than_two_points() -> None:
    battery = BatteryParameters(min_soc_percentage={0: 35, 10: 30, 25: 15, 35: 15})

    assert battery.min_soc_at_temperature(5) == 32
    assert battery.min_soc_at_temperature(20) == 20
    assert battery.min_soc_at_temperature(30) == 15


@pytest.mark.parametrize(
    "limit",
    [
        {},
        {10: -1},
        {10: 101},
        {float("nan"): 30},
    ],
)
def test_invalid_temperature_soc_lookup_is_rejected(limit) -> None:
    with pytest.raises(ValidationError):
        BatteryParameters(min_soc_percentage=limit)


def test_temperature_soc_ranges_must_not_cross() -> None:
    with pytest.raises(ValidationError, match="cannot exceed"):
        BatteryParameters(
            min_soc_percentage={10: 30, 25: 15},
            max_soc_percentage={10: 20, 25: 100},
        )


def test_terminal_target_must_fit_all_temperature_ranges() -> None:
    with pytest.raises(ValidationError, match="within min_soc and max_soc"):
        BatteryParameters(
            min_soc_percentage={10: 20, 25: 50},
            terminal_soc_target_percentage=40,
        )


def test_static_soc_limits_remain_backward_compatible() -> None:
    battery = BatteryParameters(min_soc_percentage=20, max_soc_percentage=90)

    assert battery.min_soc_at_temperature(-20) == 20
    assert battery.max_soc_at_temperature(35) == 90
    assert resolve_soc_limit(20, 15) == 20
