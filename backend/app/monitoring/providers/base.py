"""Traffic provider adapter interface."""
from abc import ABC, abstractmethod

from ...schemas.monitoring import Incident, ProviderStatus


class TrafficProvider(ABC):
    """Adapter for a documented live traffic/incident source. Credentials come from env vars only."""

    name: str = "provider"

    @abstractmethod
    def status(self) -> ProviderStatus:
        """Configuration/availability; never fabricate data."""

    @abstractmethod
    def fetch_incidents(self) -> list[Incident]:
        """Genuine incidents (origin='live_provider', source=self.name); [] when unavailable."""


class UnavailableProvider(TrafficProvider):
    """Used when no provider is configured or no adapter is implemented for the configured name."""

    def __init__(self, name: str = "none") -> None:
        self.name = name

    def status(self) -> ProviderStatus:
        msg = ("No live traffic provider is configured. Live monitoring is unavailable; only manual test "
               "incidents can be used." if self.name == "none" else
               f"Provider '{self.name}' is configured but no adapter is implemented. Live monitoring is unavailable.")
        return ProviderStatus(name=self.name, available=False, live=False, message=msg)

    def fetch_incidents(self) -> list[Incident]:
        return []
