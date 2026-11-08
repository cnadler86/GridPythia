"""Tests for inverter status request/response schemas."""

import pytest
from pydantic import ValidationError

from GridPythia.server.models import InverterStatusRequest, InverterStatusResponse


def test_temperature_is_optional_for_legacy_status_requests() -> None:
    request = InverterStatusRequest(soc=50)

    assert request.temperature_c is None


def test_status_request_accepts_temperature_and_response_exposes_it() -> None:
    request = InverterStatusRequest(soc=50, temperature_c=8.5)
    response = InverterStatusResponse(
        device_id="inv1",
        soc=request.soc,
        mode=request.mode,
        mode_name="IDLE",
        temperature_c=request.temperature_c,
        reported_at="2026-11-08T10:00:00+00:00",
        age_s=0,
        is_fresh=True,
    )

    assert response.temperature_c == 8.5


def test_status_request_rejects_non_finite_temperature() -> None:
    with pytest.raises(ValidationError):
        InverterStatusRequest(soc=50, temperature_c=float("nan"))
