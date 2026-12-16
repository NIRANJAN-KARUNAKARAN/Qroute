"""Pareto dominance, non-dominated sorting, crowding distance, Tchebycheff scalarisation.

All vectors are COSTS (lower is better, normalised to [0, 1]).
"""
import numpy as np


def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """True if a is no worse than b everywhere and strictly better somewhere."""
    return bool(np.all(a <= b) and np.any(a < b))


def non_dominated_sort(costs: np.ndarray) -> list[list[int]]:
    """Fronts of indices; front 0 is the Pareto-optimal set."""
    n = len(costs)
    dominated_by = [[j for j in range(n) if j != i and dominates(costs[i], costs[j])] for i in range(n)]
    count = [sum(dominates(costs[j], costs[i]) for j in range(n) if j != i) for i in range(n)]
    fronts, current = [], [i for i in range(n) if count[i] == 0]
    while current:
        fronts.append(current)
        nxt = []
        for i in current:
            for j in dominated_by[i]:
                count[j] -= 1
                if count[j] == 0:
                    nxt.append(j)
        current = nxt
    return fronts


def pareto_ranks(costs: np.ndarray) -> list[int]:
    """Front number per row (0 = non-dominated)."""
    ranks = [0] * len(costs)
    for r, front in enumerate(non_dominated_sort(costs)):
        for i in front:
            ranks[i] = r
    return ranks


def crowding_distance(costs: np.ndarray, front: list[int]) -> dict[int, float]:
    """NSGA-II crowding distance within one front."""
    dist = {i: 0.0 for i in front}
    if len(front) <= 2:
        return {i: float("inf") for i in front}
    for m in range(costs.shape[1]):
        order = sorted(front, key=lambda i: costs[i, m])
        span = costs[order[-1], m] - costs[order[0], m]
        dist[order[0]] = dist[order[-1]] = float("inf")
        if span > 0:
            for a, b, c in zip(order, order[1:], order[2:]):
                dist[b] += (costs[c, m] - costs[a, m]) / span
    return dist


def tchebycheff(costs: np.ndarray, weights: np.ndarray, rho: float = 0.05) -> np.ndarray:
    """Augmented weighted Tchebycheff: max_i(w_i c_i) + rho * sum_i(w_i c_i)."""
    weighted = costs * weights
    return weighted.max(axis=1) + rho * weighted.sum(axis=1)
