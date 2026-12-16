"""Command line: preprocess | train | predict | graph | routes."""
import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app import services  # noqa: E402
from app.exceptions import QRouteError  # noqa: E402
from app.schemas.common import Coordinate, ImportConfig  # noqa: E402


def point(text: str) -> Coordinate:
    lat, lon = text.split(",")
    return Coordinate(lat=float(lat), lon=float(lon))


def main() -> int:
    parser = argparse.ArgumentParser(description="Q-Route core")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preprocess"); p.add_argument("data"); p.add_argument("--config", required=True)
    p = sub.add_parser("train"); p.add_argument("processed"); p.add_argument("--target")
    p = sub.add_parser("predict"); p.add_argument("processed"); p.add_argument("--road-id", action="append")
    p = sub.add_parser("graph"); p.add_argument("--place"); p.add_argument("--osm-file")
    p = sub.add_parser("routes")
    p.add_argument("--source", required=True, help="lat,lon"); p.add_argument("--dest", required=True, help="lat,lon")
    p.add_argument("--osm-file"); p.add_argument("-k", type=int, default=3); p.add_argument("--out")
    args = parser.parse_args()
    logging.basicConfig(level="INFO")
    try:
        if args.cmd == "preprocess":
            config = ImportConfig.model_validate_json(Path(args.config).read_text(encoding="utf-8"))
            result = services.preprocess_traffic_data(args.data, config)
        elif args.cmd == "train":
            result = services.train_traffic_model(args.processed, args.target)
        elif args.cmd == "predict":
            result = [x.model_dump() for x in services.predict_traffic(args.processed, args.road_id)]
        elif args.cmd == "graph":
            g = services.get_road_graph(place=args.place, osm_file=args.osm_file)
            result = {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(), **{
                "source": g.graph.get("data_source"), "attribution": "© OpenStreetMap contributors"}}
        else:
            src, dst = point(args.source), point(args.dest)
            g = (services.get_road_graph(osm_file=args.osm_file) if args.osm_file
                 else services.get_road_graph(points=[src, dst]))
            routes = services.generate_candidate_routes(g, src, dst, args.k)
            result = [r.model_dump() for r in routes]
            if args.out:
                Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2, default=str))
        return 0
    except (QRouteError, ValueError, OSError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
