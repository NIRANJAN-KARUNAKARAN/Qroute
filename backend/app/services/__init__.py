"""Stable public interface for Part 2. Import from `app.services`."""
from ..config import Settings
from ..data.preprocessing import preprocess_traffic_data
from ..prediction.predict import predict_traffic
from ..prediction.train import train_traffic_model
from ..road_network.geocoding import geocode
from ..road_network.osm_loader import get_road_graph
from ..routing.route_generator import generate_candidate_routes
from ..routing.route_metrics import calculate_route_metrics
from ..schemas.route import CandidateRoute, RouteRequest

__all__ = ["preprocess_traffic_data", "train_traffic_model", "predict_traffic", "get_road_graph",
           "generate_candidate_routes", "calculate_route_metrics", "find_routes"]


def find_routes(request: RouteRequest, settings: Settings | None = None) -> list[CandidateRoute]:
    """Geocode if needed, load the area graph and generate candidates."""
    source = request.source or geocode(request.source_place)
    destination = request.destination or geocode(request.destination_place)
    graph = get_road_graph(points=[source, destination], settings=settings)
    return generate_candidate_routes(graph, source, destination, request.k, request.max_overlap, settings)
