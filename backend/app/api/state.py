"""Process-wide API state: sessions, incidents, run history."""
import threading
import uuid
from collections import OrderedDict

from ..monitoring import IncidentService, Session

incidents = IncidentService()
runs: list[dict] = []
_sessions: "OrderedDict[str, Session]" = OrderedDict()
_lock = threading.Lock()


def new_session_id() -> str:
    return uuid.uuid4().hex[:12]


def put_session(session: Session, limit: int) -> None:
    with _lock:
        _sessions[session.session_id] = session
        while len(_sessions) > limit:
            _sessions.popitem(last=False)


def get_session(session_id: str) -> Session | None:
    with _lock:
        return _sessions.get(session_id)


def all_sessions() -> list[Session]:
    with _lock:
        return list(_sessions.values())


def reset() -> None:
    incidents.clear()
    runs.clear()
    with _lock:
        _sessions.clear()
