"""Exception hierarchy. Every expected failure derives from QRouteError."""


class QRouteError(Exception):
    """Base class for expected Q-Route failures."""


class DataValidationError(QRouteError):
    """Dataset or input is invalid."""


class InsufficientDataError(QRouteError):
    """Not enough real data for the requested training or forecast."""


class ModelNotFoundError(QRouteError):
    """No trained model is available."""


class InvalidCoordinateError(QRouteError):
    """Coordinate is out of bounds or too far from any road."""


class NetworkUnavailableError(QRouteError):
    """An external map or geocoding service could not be used."""


class NoRouteError(QRouteError):
    """No feasible directed route exists."""
