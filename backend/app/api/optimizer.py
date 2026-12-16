"""Benchmark and analytics endpoints."""
import logging
import statistics

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..config import Settings
from ..optimizer.benchmark import load_benchmark, run_benchmark, save_benchmark
from ..schemas.optimization import BenchmarkResult
from . import state

log = logging.getLogger(__name__)
router = APIRouter(tags=["analytics"])


class BenchmarkRequest(BaseModel):
    session_id: str
    n_seeds: int = Field(30, ge=1, le=200)


@router.post("/optimizer/benchmark", response_model=BenchmarkResult)
def benchmark(req: BenchmarkRequest) -> BenchmarkResult:
    """Run QIEA, NSGA-II and weighted sum on the session's candidates with identical conditions."""
    s = state.get_session(req.session_id)
    if s is None:
        raise HTTPException(404, "unknown session_id")
    o = s.options
    result = run_benchmark(s.optimization.objectives, list(range(req.n_seeds)), o.population, o.generations)
    save_benchmark(result, Settings().eval_dir)
    return result


@router.get("/analytics")
def analytics() -> dict:
    """Everything evaluated so far; absent items are None (the UI shows 'Not evaluated yet')."""
    from .routes import prediction_info
    s = Settings()
    info = prediction_info()
    meta = info["model"]
    times = [t for sess in state.all_sessions() for t in sess.response_times_ms]
    return {
        "prediction": None if meta is None else {"version": meta["version"], "target": meta["target"],
                                                 "metrics": meta["metrics"], "data_range_utc": meta["data_range_utc"]},
        "datasets": info["datasets"],
        "benchmark": load_benchmark(s.eval_dir),
        "optimization_runs": state.runs[-20:],
        "reroute_response_ms": None if not times else {"count": len(times), "mean": statistics.mean(times),
                                                       "max": max(times)},
    }
