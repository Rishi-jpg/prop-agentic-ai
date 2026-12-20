import asyncio
from datetime import datetime
import uuid
from fastmcp import FastMCP

from src.domain.models import TourBooking, UnitStatus
from src.storage.db import get_default_store

mcp = FastMCP("LeasingService")


@mcp.tool()
async def search_available_units(
    max_rent: float | None = None,
    min_bedrooms: int | None = None,
    pet_friendly: bool | None = None,
    couple_friendly: bool | None = None,
) -> list[dict]:
    """Search for available rental units based on optional filtering criteria.

    Args:
        max_rent: Maximum monthly rent allowed.
        min_bedrooms: Minimum number of bedrooms required (use 0 for studio).
        pet_friendly: If True, only return units that allow pets.
        couple_friendly: If True, only return units that allow couples.
    """
    store = get_default_store()
    units = await asyncio.to_thread(
        store.search_units,
        max_rent=max_rent,
        min_bedrooms=min_bedrooms,
        pet_friendly=pet_friendly,
        couple_friendly=couple_friendly,
    )
    return [unit.model_dump() for unit in units]


@mcp.tool()
async def check_income_qualification(unit_id: str, monthly_gross_income: float) -> dict:
    """Verify if a prospect meets the 3x monthly rent income requirement."""
    unit = await asyncio.to_thread(get_default_store().get_unit, unit_id)
    if not unit:
        return {"error": f"Unit '{unit_id}' not found."}

    required = unit.monthly_rent * 3.0
    return {
        "unit_id": unit_id,
        "monthly_rent": unit.monthly_rent,
        "required_monthly_income": required,
        "applicant_monthly_income": monthly_gross_income,
        "qualified": monthly_gross_income >= required,
    }


@mcp.tool()
async def book_property_tour(
    unit_id: str,
    prospect_name: str,
    prospect_email: str,
    scheduled_time_iso: str,
    idempotency_key: str | None = None,
) -> dict:
    """Book an in-person tour for an available unit (time in ISO 8601 format)."""
    store = get_default_store()
    unit = await asyncio.to_thread(store.get_unit, unit_id)
    if not unit:
        return {"error": f"Unit '{unit_id}' not found."}
    if unit.status != UnitStatus.AVAILABLE:
        return {"error": f"Unit '{unit_id}' is {unit.status.value} and cannot be toured."}

    try:
        scheduled_dt = datetime.fromisoformat(scheduled_time_iso)
    except ValueError:
        return {"error": "Invalid date format. Use ISO 8601, e.g. '2026-11-25T14:00:00'."}

    booking = TourBooking(
        booking_id=f"TOUR-{uuid.uuid4().hex[:6].upper()}",
        unit_id=unit_id,
        prospect_name=prospect_name,
        prospect_email=prospect_email,
        scheduled_time=scheduled_dt,
    )
    saved = await asyncio.to_thread(
        store.save_tour, booking, idempotency_key=idempotency_key
    )
    return saved.model_dump(mode="json")
