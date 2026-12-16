"""Module 6: recommendation from Part 1 routes + optimizer output."""
import logging

from ..exceptions import DataValidationError
from ..schemas.optimization import DIRECTIONS, OptimizationResult, RankedRoute, Recommendation, TradeOff
from ..schemas.route import CandidateRoute
from .explanations import explain

log = logging.getLogger(__name__)


def recommend_route(routes: list[CandidateRoute], optimization: OptimizationResult) -> Recommendation:
    """Recommend the QIEA's best route; keep every objective value, rank and trade-off visible."""
    by_id = {r.route_id: r for r in routes}
    ev = optimization.objectives
    if not routes or {r.route_id for r in ev.routes} != set(by_id):
        raise DataValidationError("routes and optimization result do not describe the same candidates")
    rec_id = optimization.qiea.best_route_id
    row = {r.route_id: r for r in ev.routes}
    score = {s.route_id: s for s in optimization.scores}
    order = optimization.qiea.ranking + optimization.qiea.unseen_route_ids
    ranking = [RankedRoute(route_id=rid, rank=i, pareto_rank=score[rid].pareto_rank,
                           tchebycheff=score[rid].tchebycheff, values=row[rid].values,
                           normalized_cost=row[rid].normalized_cost) for i, rid in enumerate(order, 1)]
    tradeoffs = []
    for rid in order:
        if rid == rec_id:
            continue
        diff, better, worse = {}, [], []
        for name in ev.active:
            d = row[rid].values[name].value - row[rec_id].values[name].value
            diff[name] = d
            if abs(d) > 1e-9:
                alt_better = d < 0 if DIRECTIONS[name] == "min" else d > 0
                (better if alt_better else worse).append(name)
        tradeoffs.append(TradeOff(route_id=rid, differences=diff, better_in=better, worse_in=worse))
    rec = by_id[rec_id]
    time_kind = row[rec_id].values["time"].kind
    caveats = ["No live traffic is used. Travel time is " + (
        "a static estimate from OpenStreetMap speed tags / assumed road-class speeds; it ignores signals, turns "
        "and congestion." if time_kind == "estimated" else f"based on: {rec.time_source}.")]
    if rec.assumed_speed_distance_share > 0:
        caveats.append(f"{rec.assumed_speed_distance_share:.0%} of this route's distance uses assumed default speeds.")
    return Recommendation(
        route_id=rec_id, ranking=ranking, explanation=explain(rec_id, optimization, rec.assumed_speed_distance_share,
                                                              time_kind),
        tradeoffs=tradeoffs, weights=ev.weights, active_objectives=ev.active, excluded_objectives=ev.excluded,
        caveats=caveats)
