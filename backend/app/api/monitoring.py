"""System status, incidents, monitoring and re-routing endpoints."""
import logging

from fastapi import APIRouter, HTTPException

from ..config import Settings
from ..exceptions import DataValidationError
from ..monitoring import monitor_route, process_incident
from ..monitoring.incident_service import poll_provider
from ..monitoring.providers import get_provider
from ..schemas.monitoring import Incident, IncidentInput, MonitorDecision, RerouteEvent
from . import state

log = logging.getLogger(__name__)
router = APIRouter(tags=["monitoring"])


def _session(session_id: str):
    s = state.get_session(session_id)
    if s is None:
        raise HTTPException(404, "unknown session_id")
    return s


@router.get("/system/status")
def system_status() -> dict:
    s = Settings()
    provider = get_provider(s).status()
    return {"api": "ok", "model_available": (s.model_dir / "LATEST").exists(), "provider": provider.model_dump(),
            "live_traffic": provider.available and provider.live,
            "manual_incidents_supported": True, "active_incidents": len(state.incidents.active()),
            "sessions": len(state.all_sessions()),
            "benchmark_available": (s.eval_dir / "benchmark_latest.json").is_file(),
            "map_attribution": "© OpenStreetMap contributors (ODbL)"}


@router.post("/incidents", response_model=Incident, status_code=201)
def submit_incident(data: IncidentInput) -> Incident:
    """Register a MANUAL TEST incident (never presented as live traffic)."""
    graph = _session(data.session_id).graph if data.session_id else None
    return process_incident(state.incidents, data, graph)


@router.get("/incidents", response_model=list[Incident])
def list_incidents() -> list[Incident]:
    poll_provider(state.incidents, get_provider())
    return state.incidents.active()


@router.delete("/incidents/{incident_id}", status_code=204)
def delete_incident(incident_id: str) -> None:
    if not state.incidents.remove(incident_id):
        raise HTTPException(404, "unknown incident_id")


@router.post("/monitoring/{session_id}/check", response_model=MonitorDecision)
def check(session_id: str) -> MonitorDecision:
    """Evaluate active incidents against the session's current route; re-route only if justified."""
    s = _session(session_id)
    poll_provider(state.incidents, get_provider())
    return monitor_route(s, state.incidents.active())


@router.post("/reroute/{session_id}", response_model=MonitorDecision)
def reroute(session_id: str) -> MonitorDecision:
    """Force recalculation now (thresholds and interval ignored)."""
    s = _session(session_id)
    return monitor_route(s, state.incidents.active(), force=True)


@router.get("/monitoring/{session_id}")
def monitoring_status(session_id: str) -> dict:
    s = _session(session_id)
    return {"session_id": s.session_id, "current_route_id": s.recommendation.route_id,
            "config": s.config.model_dump(), "reroute_log": [e.model_dump() for e in s.log],
            "response_times_ms": s.response_times_ms, "live_data": False}
