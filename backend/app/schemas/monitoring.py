"""Incident, monitoring and re-routing schemas."""
import uuid
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from .common import Coordinate
from .optimization import OptimizeOptions, OptimizationResult, Recommendation
from .route import CandidateRoute, RouteRequest

MANUAL_SOURCE = "MANUAL TEST INPUT (user-entered, not live traffic)"


class IncidentInput(BaseModel):
    """User-submitted test incident. Location: road_ids and/or (location + radius_m)."""

    kind: Literal["closure", "congestion", "accident"]
    road_ids: list[str] = Field(default_factory=list)
    location: Coordinate | None = None
    radius_m: float | None = Field(None, gt=0, le=5000)
    speed_kmh: float | None = Field(None, gt=0, le=200, description="reported speed; required unless closure")
    description: str = Field("", max_length=300)
    expires_at: datetime | None = None
    session_id: str | None = None

    @model_validator(mode="after")
    def _check(self) -> "IncidentInput":
        if not self.road_ids and not (self.location and self.radius_m):
            raise ValueError("give road_ids or location with radius_m")
        if self.kind != "closure" and self.speed_kmh is None:
            raise ValueError("speed_kmh is required for congestion and accident incidents")
        return self


class Incident(IncidentInput):
    """Stored incident with mandatory provenance."""

    incident_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:10])
    origin: Literal["manual_test", "live_provider"] = "manual_test"
    source: str = MANUAL_SOURCE
    reported_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def active_at(self, now: datetime) -> bool:
        return self.expires_at is None or self.expires_at > now


class ProviderStatus(BaseModel):
    name: str
    available: bool
    live: bool
    message: str
    last_update: str | None = None


class RerouteConfig(BaseModel):
    min_improvement_pct: float = Field(10.0, ge=0, le=100)
    min_interval_s: float = Field(120.0, ge=0)


class OptimizeRequest(RouteRequest):
    """RouteRequest plus optimizer and re-routing settings."""

    options: OptimizeOptions = Field(default_factory=OptimizeOptions)
    rerouting: RerouteConfig = Field(default_factory=RerouteConfig)


class RerouteEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    at: str
    trigger: Literal["closure", "improvement", "manual_request"]
    reason: str
    from_route_id: str
    to_route_id: str
    old_time_min: float | None
    new_time_min: float
    improvement_pct: float | None
    incident_ids: list[str]
    incident_origins: list[str]
    response_time_ms: float


class MonitorDecision(BaseModel):
    session_id: str
    checked_at: str
    action: Literal["no_change", "rerouted", "kept_below_threshold", "throttled", "no_route"]
    reason: str
    live_data: bool = False
    affected_incident_ids: list[str]
    current_route_blocked: bool
    current_time_min: float | None
    best_time_min: float | None
    improvement_pct: float | None
    response_time_ms: float
    event: RerouteEvent | None = None
    routes: list[CandidateRoute] | None = None
    optimization: OptimizationResult | None = None
    recommendation: Recommendation | None = None


class OptimizeResponse(BaseModel):
    session_id: str
    source: Coordinate
    destination: Coordinate
    routes: list[CandidateRoute]
    optimization: OptimizationResult
    recommendation: Recommendation
    data_notice: str
    generated_at: str
