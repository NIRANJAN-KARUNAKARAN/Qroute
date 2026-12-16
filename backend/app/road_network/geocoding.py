"""Place-name lookup through OSMnx (Nominatim)."""
import osmnx as ox

from ..exceptions import InvalidCoordinateError, NetworkUnavailableError
from ..schemas.common import Coordinate

INDIA_BOUNDS = (6.0, 37.6, 68.0, 97.5)  # lat_min, lat_max, lon_min, lon_max (bounding box only)


def validate_india(point: Coordinate) -> Coordinate:
    """Reject points outside India's bounding box."""
    lat_min, lat_max, lon_min, lon_max = INDIA_BOUNDS
    if not (lat_min <= point.lat <= lat_max and lon_min <= point.lon <= lon_max):
        raise InvalidCoordinateError(f"({point.lat}, {point.lon}) is outside India; check lat/lon order")
    return point


def geocode(place: str) -> Coordinate:
    """Resolve a place name to a coordinate in India."""
    try:
        lat, lon = ox.geocode(place)
    except Exception as exc:  # requests and OSMnx raise many types
        raise NetworkUnavailableError(f"geocoding failed for {place!r}: {exc}") from exc
    return validate_india(Coordinate(lat=lat, lon=lon))
