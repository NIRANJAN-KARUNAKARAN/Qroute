"""Classical baselines evaluated on the same costs and fitness as the QIEA.

* weighted_sum: exhaustive scoring by sum_i w_i c_i (exact on small candidate sets).
* NSGA-II: binary-index genome (same encoding as the QIEA), fast non-dominated sorting + crowding.
"""
import time
from typing import Callable

import numpy as np

from ..schemas.optimization import BaselineResult
from .pareto import crowding_distance, non_dominated_sort
from .qiea import n_qubits, pareto_of_seen, rank_visited


def run_weighted_sum(ids: list[str], costs: np.ndarray, weights: np.ndarray) -> BaselineResult:
    start = time.perf_counter()
    score = costs @ weights
    order = sorted(range(len(ids)), key=lambda i: (score[i], i))
    front = non_dominated_sort(costs)[0]
    return BaselineResult(name="weighted_sum", best_route_id=ids[order[0]], ranking=[ids[i] for i in order],
                          pareto_front=[ids[i] for i in front], evaluations=len(ids),
                          elapsed_ms=(time.perf_counter() - start) * 1000)


def run_nsga2(ids: list[str], key_fn: Callable[[int], tuple], costs: np.ndarray,
              population: int, generations: int, seed: int) -> BaselineResult:
    """NSGA-II with the same evaluation budget as the QIEA (population * generations)."""
    start = time.perf_counter()
    n, q = len(ids), n_qubits(len(ids))
    rng = np.random.default_rng(seed)
    pop = [int(i) for i in rng.integers(0, n, population)]
    seen: dict[int, tuple] = {i: key_fn(i) for i in pop}
    evaluations = population

    def select(pool: list[int], rank: dict[int, int], crowd: dict[int, float]) -> int:
        a, b = rng.integers(0, len(pool), 2)
        x, y = pool[a], pool[b]
        return x if (rank[x], -crowd[x]) <= (rank[y], -crowd[y]) else y

    for _ in range(generations - 1):
        fronts = non_dominated_sort(costs[pop])
        rank, crowd = {}, {}
        for r, front in enumerate(fronts):
            cd = crowding_distance(costs[pop], front)
            for f in front:
                rank[pop[f]] = r
                crowd[pop[f]] = max(crowd.get(pop[f], 0.0), cd[f])
        children = []
        while len(children) < population:
            p1, p2 = select(pop, rank, crowd), select(pop, rank, crowd)
            b1, b2 = format(p1, f"0{q}b"), format(p2, f"0{q}b")
            cut = int(rng.integers(1, q + 1)) if q > 1 else 1
            child = b1[:cut] + b2[cut:] if rng.random() < 0.9 else b1
            child = "".join(c if rng.random() >= 1 / q else str(1 - int(c)) for c in child)
            children.append(int(child, 2) % n)
        for c in children:
            seen.setdefault(c, key_fn(c))
        evaluations += population
        merged = pop + children
        mc = costs[merged]
        new = []
        for front in non_dominated_sort(mc):
            if len(new) + len(front) <= population:
                new += [merged[i] for i in front]
            else:
                cd = crowding_distance(mc, front)
                new += [merged[i] for i in sorted(front, key=lambda i: -cd[i])[: population - len(new)]]
                break
        pop = new
    ranking, _ = rank_visited(ids, {i: seen[i] for i in set(pop)})
    return BaselineResult(name="nsga2", best_route_id=ranking[0], ranking=ranking,
                          pareto_front=[ids[i] for i in pareto_of_seen(costs, {i: seen[i] for i in set(pop)})],
                          evaluations=evaluations, elapsed_ms=(time.perf_counter() - start) * 1000)
