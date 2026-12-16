"""optimize_routes: objectives -> fitness -> QIEA, plus baselines on the same data."""
import logging
import time

import networkx as nx
import numpy as np

from ..schemas.optimization import OptimizationResult, OptimizeOptions, RouteScore
from ..schemas.route import CandidateRoute
from .baselines import run_nsga2, run_weighted_sum
from .objectives import ObjectiveData, evaluate_route_objectives
from .pareto import pareto_ranks, tchebycheff
from .qiea import QIEAConfig, run_qiea

log = logging.getLogger(__name__)
FITNESS = ("Route i has normalised costs c_ij in [0,1] (0 best) over active objectives j with weights w_j (sum 1). "
           "Fitness key F(i) = (R(i), T(i)), compared lexicographically, lower is better: R = Pareto front "
           "number, T = max_j(w_j c_ij) + 0.05 * sum_j(w_j c_ij) (augmented Tchebycheff).")


def fitness_inputs(evaluation) -> tuple[np.ndarray, np.ndarray]:
    costs = np.array([[r.normalized_cost[n] for n in evaluation.active] for r in evaluation.routes])
    return costs, np.array([evaluation.weights[n] for n in evaluation.active])


def make_key_fn(costs: np.ndarray, weights: np.ndarray):
    ranks, tch = pareto_ranks(costs), tchebycheff(costs, weights)
    return (lambda i: (float(ranks[i]), float(tch[i]))), ranks, tch


def optimize_routes(routes: list[CandidateRoute], graph: nx.MultiDiGraph, options: OptimizeOptions | None = None,
                    data: ObjectiveData | None = None) -> OptimizationResult:
    """Rank candidate routes with the QIEA; run weighted-sum and NSGA-II baselines on identical inputs."""
    options = options or OptimizeOptions()
    start = time.perf_counter()
    ev = evaluate_route_objectives(routes, graph, options.objectives, options.weights, data)
    ids = [r.route_id for r in routes]
    costs, w = fitness_inputs(ev)
    key_fn, ranks, tch = make_key_fn(costs, w)
    qiea = run_qiea(ids, key_fn, costs, QIEAConfig(population=options.population, generations=options.generations,
                                                   seed=options.seed))
    baselines = {"weighted_sum": run_weighted_sum(ids, costs, w),
                 "nsga2": run_nsga2(ids, key_fn, costs, options.population, options.generations, options.seed)}
    pos = {rid: i for i, rid in enumerate(qiea.ranking, 1)}
    ws = costs @ w
    scores = [RouteScore(route_id=rid, pareto_rank=int(ranks[i]), tchebycheff=float(tch[i]),
                         weighted_sum=float(ws[i]), qiea_rank=pos.get(rid)) for i, rid in enumerate(ids)]
    front = [ids[i] for i in range(len(ids)) if ranks[i] == 0]
    result = OptimizationResult(objectives=ev, scores=scores, pareto_front=front, qiea=qiea, baselines=baselines,
                                options=options, fitness=FITNESS, elapsed_ms=(time.perf_counter() - start) * 1000)
    log.info("optimized %d routes in %.1f ms (best %s)", len(ids), result.elapsed_ms, qiea.best_route_id)
    return result
