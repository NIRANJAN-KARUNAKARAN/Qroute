"""QIEA vs NSGA-II vs weighted sum on one candidate set, over several seeds."""
import json
from pathlib import Path

import numpy as np

from ..schemas.optimization import BenchmarkAlgorithm, BenchmarkResult
from .baselines import run_nsga2, run_weighted_sum
from .engine import fitness_inputs, make_key_fn
from .pareto import non_dominated_sort
from .qiea import QIEAConfig, run_qiea

NOTE = ("Exhaustive evaluation of every candidate is exact on small candidate sets, so this benchmark measures "
        "how reliably each heuristic reaches that optimum and at what cost; it does not show QIEA superiority "
        "unless the numbers above do. Weighted sum has no stochastic runs and optimises a different scalar.")


def run_benchmark(evaluation, seeds: list[int], population: int, generations: int) -> BenchmarkResult:
    ids = [r.route_id for r in evaluation.routes]
    costs, w = fitness_inputs(evaluation)
    key_fn, ranks, tch = make_key_fn(costs, w)
    keys = [key_fn(i) for i in range(len(ids))]
    opt = min(range(len(ids)), key=lambda i: (keys[i], i))
    front = set(non_dominated_sort(costs)[0])
    idx = {rid: i for i, rid in enumerate(ids)}

    def summarise(name, outs, stochastic=True):
        best = [idx[o.best_route_id] for o in outs]
        recalls = [len({idx[r] for r in (o.pareto_archive if hasattr(o, "pareto_archive") else o.pareto_front)}
                       & front) / len(front) for o in outs]
        return BenchmarkAlgorithm(
            name=name, runs=len(outs), mean_time_ms=float(np.mean([o.elapsed_ms for o in outs])),
            mean_evaluations=float(np.mean([o.evaluations for o in outs])),
            found_optimum_rate=float(np.mean([keys[b] == keys[opt] for b in best])) if stochastic else None,
            pareto_recall_mean=float(np.mean(recalls)),
            on_pareto_front_rate=float(np.mean([b in front for b in best])),
            mean_tchebycheff_regret=float(np.mean([tch[b] - tch[opt] for b in best])))

    q = [run_qiea(ids, key_fn, costs, QIEAConfig(population, generations, s)) for s in seeds]
    n = [run_nsga2(ids, key_fn, costs, population, generations, s) for s in seeds]
    ws = [run_weighted_sum(ids, costs, w)]
    algs = [summarise("qiea", q), summarise("nsga2", n), summarise("weighted_sum", ws, stochastic=False)]
    return BenchmarkResult(
        n_routes=len(ids), objectives=evaluation.active, weights=evaluation.weights, seeds=seeds,
        population=population, generations=generations, exhaustive_optimum_route_id=ids[opt],
        true_pareto_front=[ids[i] for i in sorted(front)], algorithms=algs, note=NOTE)


def save_benchmark(result: BenchmarkResult, eval_dir: Path) -> Path:
    eval_dir.mkdir(parents=True, exist_ok=True)
    path = eval_dir / "benchmark_latest.json"
    path.write_text(json.dumps(result.model_dump(), indent=2), encoding="utf-8")
    return path


def load_benchmark(eval_dir: Path) -> dict | None:
    path = eval_dir / "benchmark_latest.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
