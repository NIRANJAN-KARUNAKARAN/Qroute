"""Route request/response schemas."""
from pydantic import BaseModel, Field, model_validator

from .common import Coordinate


class RouteRequest(BaseModel):
    """Either coordinates or a place name is needed for each end."""

    source: Coordinate | None = None
    destination: Coordinate | None = None
    source_place: str | None = None
    destination_place: str | None = None
    k: int = Field(3, ge=1, le=10)
    max_overlap: float = Field(0.8, ge=0, le=1)

    @model_validator(mode="after")
    def _ends(self) -> "RouteRequest":
        for end in ("source", "destination"):
            if getattr(self, end) is None and not getattr(self, f"{end}_place"):
                raise ValueError(f"provide {end} or {end}_place")
        return self


class Geometry(BaseModel):
    """GeoJSON LineString, coordinates ordered [lon, lat]."""

    type: str = "LineString"
    coordinates: list[list[float]]


class CandidateRoute(BaseModel):
    """A feasible route with provenance."""

    route_id: str
    node_ids: list[int]
    road_ids: list[str]
    geometry: Geometry
    distance_km: float
    estimated_travel_time_minutes: float
    estimated_average_speed_kmh: float | None = None
    risk_score: float | None = None
    reliability: dict | None = None
    time_source: str
    assumed_speed_distance_share: float
    data_source: str
    generated_at: str
    attribution: str = "© OpenStreetMap contributors (ODbL)"
