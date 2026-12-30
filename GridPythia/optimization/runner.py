"""Core optimization orchestration layer.

Connects prediction fetching with MILP solving, enforcing TZ awareness and
proper 15-minute slot alignment.  This layer is intentionally free of server
concerns (HTTP, MQTT, WebSocket, state singletons).

Usage example::

    result = await run_optimization(
        start=datetime.now(tz=ZoneInfo("Europe/Berlin")),
        end=datetime.now(tz=ZoneInfo("Europe/Berlin")) + timedelta(hours=48),
        prediction=prediction,
        optimizer=optimizer,
        dt_hours=0.25,
        soc={"SF800Pro": 960.0},
        initial_modes={"SF800Pro": InverterMode.IDLE},
    )
    solution = result.solution
    print(result.solver_start.isoformat())
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
from structlog import get_logger

from GridPythia.optimization.solution import LinearSolution, OptimizationObjective
from GridPythia.optimization.solver import LinearOptimizer
from GridPythia.prediction.base import floor_to_slot, round_to_slot
from GridPythia.prediction.prediction import Prediction, PredictionData
from GridPythia.simulation.devices import InverterMode

logger = get_logger(__name__)


@dataclass(frozen=True)
class OptimizationResult:
    """Result of a single optimization run.

    Attributes:
        solution:     MILP solver output.
        fetch_pdata:  Full prediction data fetched from providers,
                      spanning ``[floor(start), last_slot_before(end)]``.
        solver_pdata: Prediction slice actually passed to the solver,
                      starting at ``round(start)`` (nearest slot boundary).
        solver_start: First timestamp of *solver_pdata*  (== ``round_to_slot(start)``).
        soc_limits:   Effective per-inverter ``(min_soc_pct, max_soc_pct)`` used by the solver.
    """

    solution: LinearSolution
    fetch_pdata: PredictionData
    solver_pdata: PredictionData
    solver_start: datetime
    soc_limits: dict[str, tuple[float, float]] = field(default_factory=dict)


def extract_min_temperature_c(
    temperature_c: Any,
    *,
    dt_hours: float,
    window_hours: float = 24.0,
) -> float | None:
    """Return the minimum finite temperature [°C] over the first *window_hours*."""
    if temperature_c is None or len(temperature_c) == 0:
        return None
    arr = np.asarray(temperature_c, dtype=float).ravel()
    if dt_hours > 0 and window_hours > 0:
        n_steps = max(1, round(window_hours / dt_hours))
        arr = arr[:n_steps]
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return None
    return float(np.min(finite))


def extract_outdoor_temperature_c(
    pdata: PredictionData,
    *,
    window_hours: float = 24.0,
) -> float | None:
    """Return the minimum finite outdoor forecast temperature [°C] over *window_hours*.

    Uses the first ``round(window_hours / pdata.dt_hours)`` entries of
    ``pdata.weather_by_channel["temperature_c"]`` so winter/frost SoC limits apply
    proactively ahead of cold nights.  Returns ``None`` if no finite weather
    temperature is available.
    """
    return extract_min_temperature_c(
        pdata.weather_by_channel.get("temperature_c"),
        dt_hours=pdata.dt_hours,
        window_hours=window_hours,
    )


async def run_optimization(
    start: datetime,
    end: datetime,
    prediction: Prediction,
    optimizer: LinearOptimizer,
    dt_hours: float,
    *,
    soc: Mapping[str, float] | None = None,
    soc_limits: Mapping[str, tuple[float, float]] | None = None,
    soc_limits_resolver: Callable[
        [PredictionData],
        Mapping[str, tuple[float, float]] | Awaitable[Mapping[str, tuple[float, float]]],
    ]
    | None = None,
    initial_modes: Mapping[str, InverterMode | int] | None = None,
    solver_opts: Mapping[str, Any] | None = None,
    objective: OptimizationObjective | None = None,
    validate_with_simulation: bool = False,
    pdata_transform: Callable[[PredictionData], PredictionData] | None = None,
) -> OptimizationResult:
    """Fetch predictions and run the MILP energy optimizer.

    Slot alignment rules:

    * ``fetch_start = floor_to_slot(start)`` – providers are always queried from
      a clean slot boundary so caches hit consistently.
    * ``solver_start = round_to_slot(start)`` – the solver starts at the nearest
      slot boundary.  When ``start`` is in the first half of a slot (e.g. 14:47
      → 14:45), the current slot is included.  When ``start`` is in the second
      half (e.g. 14:55 → 15:00), the solver starts at the next boundary and the
      caller is responsible for stitching the skipped slot from a prior plan.
    * ``fetch_end   = last slot before (start + hours)`` – the fetch window covers
      the full requested range but never adds spurious slots when the end already
      falls on a boundary.

    The optional *pdata_transform* callback (e.g. ``services.apply_appliance_loads``)
    is applied to the full *fetch_pdata* **before** slicing so that appliance
    forecasts are correctly distributed across all returned slots.

    Args:
        start:      Horizon start (timezone-aware).
        end:        Horizon end (timezone-aware).
        prediction: Configured :class:`~GridPythia.prediction.prediction.Prediction`.
        optimizer:  :class:`~GridPythia.optimization.solver.LinearOptimizer`.
        dt_hours:   Slot duration in hours (must match prediction and optimizer).
        soc:        Per-inverter battery SoC in Wh.
        initial_modes: Per-inverter active mode at the start of the horizon.
        solver_opts: HiGHS option overrides for this call.
        objective:   Optimization objective override.
        validate_with_simulation: Attach a simulation parity report.
        pdata_transform: Optional callable applied to *fetch_pdata* before slicing.

    Raises:
        ValueError: If *start* or *end* are naive (timezone-unaware) datetimes.

    Returns:
        :class:`OptimizationResult` with solution and both prediction data objects.
    """
    if start.tzinfo is None:
        raise ValueError("run_optimization: start must be timezone-aware")
    if end.tzinfo is None:
        raise ValueError("run_optimization: end must be timezone-aware")

    fetch_start = floor_to_slot(start, dt_hours)
    solver_start = round_to_slot(start, dt_hours)
    fetch_hours = (end - fetch_start).total_seconds() / 3600.0

    logger.info(
        "run_optimization_start",
        requested_start=start.isoformat(),
        requested_end=end.isoformat(),
        fetch_start=fetch_start.isoformat(),
        solver_start=solver_start.isoformat(),
        fetch_hours=round(fetch_hours, 4),
        dt_hours=dt_hours,
    )

    fetch_pdata = await prediction.fetch(
        start=fetch_start,
        hours=fetch_hours,
        dt_hours=dt_hours,
    )

    if pdata_transform is not None:
        fetch_pdata = pdata_transform(fetch_pdata)

    solver_pdata = fetch_pdata.slice_from(solver_start)

    outdoor_temp_c = extract_outdoor_temperature_c(solver_pdata)
    if soc_limits is not None:
        resolved_soc_limits = dict(soc_limits)
    elif soc_limits_resolver is not None:
        raw_limits = soc_limits_resolver(solver_pdata)
        if inspect.isawaitable(raw_limits):
            raw_limits = await raw_limits
        resolved_soc_limits = dict(raw_limits)
    else:
        resolved_soc_limits = {}
        for inv in optimizer.inverters:
            if inv.battery is None:
                continue
            params = inv.battery.parameters
            resolved_soc_limits[inv.device_id] = (
                params.min_soc_at_temperature(outdoor_temp_c),
                params.max_soc_at_temperature(outdoor_temp_c),
            )

    logger.debug(
        "run_optimization_windows",
        fetch_steps=fetch_pdata.steps,
        solver_steps=solver_pdata.steps,
        fetch_first=fetch_pdata.timestamps[0].isoformat(),
        fetch_last=fetch_pdata.timestamps[-1].isoformat(),
        solver_first=solver_pdata.timestamps[0].isoformat(),
        solver_last=solver_pdata.timestamps[-1].isoformat(),
        outdoor_temperature_c=outdoor_temp_c,
        resolved_soc_limits=resolved_soc_limits,
    )

    solution = await asyncio.to_thread(
        lambda: optimizer.solve(
            solver_pdata,
            soc=dict(soc) if soc else None,
            soc_limits=resolved_soc_limits or None,
            initial_modes=dict(initial_modes) if initial_modes else None,
            objective=objective,
            solver_opts=dict(solver_opts) if solver_opts else None,
            validate_with_simulation=validate_with_simulation,
        )
    )

    logger.info(
        "run_optimization_done",
        solver_status=solution.solver_status,
        solve_time_s=round(solution.solve_time_s, 2),
        solver_start=solver_start.isoformat(),
        solver_steps=solver_pdata.steps,
        outdoor_temperature_c=outdoor_temp_c,
        soc_limits_pct=resolved_soc_limits,
    )

    return OptimizationResult(
        solution=solution,
        fetch_pdata=fetch_pdata,
        solver_pdata=solver_pdata,
        solver_start=solver_start,
        soc_limits=resolved_soc_limits,
    )
