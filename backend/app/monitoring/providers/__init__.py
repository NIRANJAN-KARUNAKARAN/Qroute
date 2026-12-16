"""Provider registry. Add real adapters here only against documented APIs."""
from ...config import Settings
from .base import TrafficProvider, UnavailableProvider

ADAPTERS: dict[str, type[TrafficProvider]] = {}


def get_provider(settings: Settings | None = None) -> TrafficProvider:
    name = (settings or Settings()).traffic_provider
    cls = ADAPTERS.get(name)
    return cls() if cls else UnavailableProvider(name or "none")


__all__ = ["TrafficProvider", "UnavailableProvider", "get_provider", "ADAPTERS"]
