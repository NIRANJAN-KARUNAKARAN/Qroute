"""Quantum-Inspired Evolutionary Algorithm (Han & Kim style) over candidate routes.

Each Q-individual holds n Q-bits (alpha_j, beta_j) = (cos t_j, sin t_j), alpha^2 + beta^2 = 1.
Measuring a Q-bit gives 1 with probability beta^2. The n measured bits form a binary
route index (route k <-> binary k); indices >= N are infeasible and re-measured.
Fitness is the lexicographic key (Pareto rank, augmented Tchebycheff) - lower is better.
"""
import math
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..schemas.optimization import QIEAResult

EPS = 0.02  # keeps probabilities away from 0/1 so amplitudes never freeze


@dataclass
class QIEAConfig:
    population: int = 10
    generations: int = 40
    seed: int = 42
    delta: float = 0.05 * math.pi   # rotation step
    patience: int = 12              # generations without improvement before stopping
    migration_period: int = 5       # global-best migration interval


def n_qubits(n_items: int) -> int:
    return max(1, math.ceil(math.log2(max(n_items, 2))))


def init_population(population: int, qubits: int) -> np.ndarray:
    """All Q-bits start in equal superposition: alpha = beta = 1/sqrt(2) (theta = pi/4)."""
    return np.full((population, qubits), math.pi / 4)


def amplitudes(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.cos(theta), np.sin(theta)


def measure(theta_row: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Collapse a Q-individual to a binary string; P(bit=1) = beta^2."""
    return (rng.random(theta_row.shape) < np.sin(theta_row) ** 2).astype(int)


def rotate(theta_row: np.ndarray, x: np.ndarray, b: np.ndarray, delta: float) -> np.ndarray:
    """Rotate toward the stored best b. Bits where x != b rotate by delta, agreeing bits by delta/4."""
    direction = np.where(b == 1, 1.0, -1.0)
    step = np.where(x != b, delta, delta / 4)
    return np.clip(theta_row + direction * step, EPS, math.pi / 2 - EPS)


def _bits(idx: int, q: int) -> np.ndarray:
    return np.array([int(c) for c in format(idx, f"0{q}b")])


def _index(bits: np.ndarray) -> int:
    return int("".join(map(str, bits)), 2)


def rank_visited(ids: list[str], seen: dict[int, tuple]) -> tuple[list[str], list[str]]:
    """Visited routes best-first, plus the routes never visited."""
    order = sorted(seen, key=lambda i: (seen[i], i))
    return [ids[i] for i in order], [ids[i] for i in range(len(ids)) if i not in seen]


def pareto_of_seen(costs: np.ndarray, seen: dict[int, tuple]) -> list[int]:
    from .pareto import non_dominated_sort
    idx = sorted(seen)
    if not idx:
        return []
    return [idx[i] for i in non_dominated_sort(costs[idx])[0]]


def run_qiea(ids: list[str], key_fn: Callable[[int], tuple], costs: np.ndarray, cfg: QIEAConfig) -> QIEAResult:
    """Run the QIEA. `key_fn(i)` is the fitness key of route i; `costs` its normalised objective rows."""
    start = time.perf_counter()
    n, q = len(ids), n_qubits(len(ids))
    rng = np.random.default_rng(cfg.seed)
    theta = init_population(cfg.population, q)
    local_bits: list[np.ndarray | None] = [None] * cfg.population
    local_key: list[tuple | None] = [None] * cfg.population
    seen: dict[int, tuple] = {}
    best_idx, best_key, best_bits = -1, None, None
    evaluations = infeasible = stall = 0
    history, stop, gen = [], "max_generations", 0

    for gen in range(1, cfg.generations + 1):
        improved = False
        measured = []
        for i in range(cfg.population):
            for _ in range(10):                      # re-measure infeasible indices
                bits = measure(theta[i], rng)
                if _index(bits) < n:
                    break
                infeasible += 1
            else:                                     # repair as a last resort
                bits = _bits(_index(bits) % n, q)
            idx = _index(bits)
            key = key_fn(idx)
            evaluations += 1
            seen[idx] = key
            measured.append(bits)
            if local_key[i] is None or key < local_key[i]:
                local_key[i], local_bits[i] = key, bits
            if best_key is None or key < best_key:   # elitism: global best is never lost
                best_idx, best_key, best_bits, improved = idx, key, bits, True
        if cfg.migration_period and gen % cfg.migration_period == 0:
            local_bits = [best_bits.copy() for _ in range(cfg.population)]
            local_key = [best_key] * cfg.population
        for i in range(cfg.population):
            theta[i] = rotate(theta[i], measured[i], local_bits[i], cfg.delta)
        p = np.sin(theta) ** 2
        certainty = float(np.mean(np.maximum(p, 1 - p)))
        history.append({"generation": gen, "best_route_id": ids[best_idx], "best_pareto_rank": best_key[0],
                        "best_tchebycheff": best_key[1], "mean_bit_certainty": round(certainty, 4)})
        stall = 0 if improved else stall + 1
        if n == 1:
            stop = "single_candidate"
            break
        if float(np.max(np.minimum(p, 1 - p))) < 0.05:
            stop = "amplitudes_converged"
            break
        if stall >= cfg.patience:
            stop = "no_improvement"
            break

    probs = np.zeros(n)
    for row in theta:
        pr = np.array([np.prod([math.sin(t) ** 2 if bit else math.cos(t) ** 2 for t, bit in zip(row, _bits(k, q))])
                       for k in range(n)])
        probs += pr
    probs /= probs.sum()
    ranking, unseen = rank_visited(ids, seen)
    return QIEAResult(
        best_route_id=ids[best_idx], ranking=ranking, unseen_route_ids=unseen,
        pareto_archive=[ids[i] for i in pareto_of_seen(costs, seen)],
        final_probabilities={ids[k]: round(float(probs[k]), 6) for k in range(n)},
        generations_run=gen, evaluations=evaluations, infeasible_measurements=infeasible,
        stop_reason=stop, seed=cfg.seed, population=cfg.population, n_qubits=q,
        elapsed_ms=(time.perf_counter() - start) * 1000, history=history)
