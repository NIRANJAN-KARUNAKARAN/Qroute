"""Shared schemas."""
from pydantic import BaseModel, Field


class Coordinate(BaseModel):
    """WGS84 point."""

    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)


class ImportConfig(BaseModel):
    """How to read a user-supplied traffic dataset."""

    column_map: dict[str, str] = Field(default_factory=dict, description="source column -> canonical name")
    speed_unit: str = Field("kmh", pattern="^(kmh|mph|ms)$")
    travel_time_unit: str = Field("s", pattern="^(s|min)$")
    timezone: str = "Asia/Kolkata"
    dayfirst: bool = False
    data_source: str = Field(min_length=1, description="Identifiable origin of the data")


class Prediction(BaseModel):
    """One forecast for one road."""

    road_id: str
    forecast_origin: str
    target_time: str
    horizon_minutes: int
    target: str
    value: float | str
