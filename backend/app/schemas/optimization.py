"""Schemas for objectives, optimizer results and recommendations."""
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator

OBJECTIVE_NAMES = ("time", "distance", "risk", "reliability", "emissions")
DIRECTIONS = {"time": "min", "distance": "min", "risk": "min", "reliability": "max", "emissions": "min"}
UNITS = {"time": "min", "distance": "km", "risk": "score", "reliability": "score", "emissions": "g CO2"}
ValueKind = Literal["measured", "estimated", "predicted", "user_supplied", "unavailable"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ObjectiveValue(BaseModel):
    """One raw objective value with provenance."""

    value: float | None
    unit: str
    kind: ValueKind
    source: str


class RouteObjectives(BaseModel):
    """Raw and normalised (0 = best, 1 = worst) objective values of one route."""

    route_id: str
    values: dict[str, ObjectiveValue]
    normalized_cost: dict[str, float]


class ObjectiveEvaluation(BaseModel):
    routes: list[RouteObjectives]
    active: list[str]
    excluded: dict[str, str]
    non_discriminating: list[str]
    weights: dict[str, float]
    directions: dict[str, str]


class OptimizeOptions(BaseModel):
    """Optimizer settings. Omitted objectives/weights mean all available objectives, equal weights."""

    objectives: list[str] | None = None
    weights: dict[str, float] | None = None
    seed: int = 42
    population: int = Field(10, ge=2, le=100)
    generations: int = Field(40, ge=1, le=500)

    @field_validator("objectives")
    @classmethod
    def _objectives(cls, v):
        if v is not None and (not v or any(n not in OBJECTIVE_NAMES for n in v)):
            raise ValueError(f"objectives must be a non-empty subset of {OBJECTIVE_NAMES}")
        return v

    @field_validator("weights")
    @classmethod
    def _weights(cls, v):
        if v is not None and (any(n not in OBJECTIVE_NAMES for n in v) or any(w < 0 for w in v.values())):
            raise ValueError(f"weights must be non-negative and keyed by {OBJECTIVE_NAMES}")
        return v


class RouteScore(BaseModel):
    route_id: str
    pareto_rank: int
    tchebycheff: float
    weighted_sum: float
    qiea_rank: int | None = Field(None, description="None if the QIEA never measured this route")


class QIEAResult(BaseModel):
    best_route_id: str
    ranking: list[str]
    unseen_route_ids: list[str]
    pareto_archive: list[str]
    final_probabilities: dict[str, float]
    generations_run: int
    evaluations: int
    infeasible_measurements: int
    stop_reason: str
    seed: int
    population: int
    n_qubits: int
    elapsed_ms: float
    history: list[dict]


class BaselineResult(BaseModel):
    name: str
    best_route_id: str
    ranking: list[str]
    pareto_front: list[str] | None = None
    evaluations: int
    elapsed_ms: float


class OptimizationResult(BaseModel):
    objectives: ObjectiveEvaluation
    scores: list[RouteScore]
    pareto_front: list[str]
    qiea: QIEAResult
    baselines: dict[str, BaselineResult]
    options: OptimizeOptions
    fitness: str
    elapsed_ms: float
    generated_at: str = Field(default_factory=utc_now)


class RankedRoute(BaseModel):
    route_id: str
    rank: int
    pareto_rank: int
    tchebycheff: float
    values: dict[str, ObjectiveValue]
    normalized_cost: dict[str, float]


class TradeOff(BaseModel):
    route_id: str
    differences: dict[str, float | None] = Field(description="alternative minus recommended, raw units")
    better_in: list[str]
    worse_in: list[str]


class Recommendation(BaseModel):
    route_id: str
    algorithm: str = "QIEA"
    ranking: list[RankedRoute]
    explanation: list[str]
    tradeoffs: list[TradeOff]
    weights: dict[str, float]
    active_objectives: list[str]
    excluded_objectives: dict[str, str]
    caveats: list[str]
    generated_at: str = Field(default_factory=utc_now)


class BenchmarkAlgorithm(BaseModel):
    name: str
    runs: int
    mean_time_ms: float
    mean_evaluations: float
    found_optimum_rate: float | None = None
    pareto_recall_mean: float | None = None
    on_pareto_front_rate: float
    mean_tchebycheff_regret: float


class BenchmarkResult(BaseModel):
    """QIEA vs baselines on one candidate set, same objective data and fitness."""

    n_routes: int
    objectives: list[str]
    weights: dict[str, float]
    seeds: list[int]
    population: int
    generations: int
    exhaustive_optimum_route_id: str
    true_pareto_front: list[str]
    algorithms: list[BenchmarkAlgorithm]
    note: str
    generated_at: str = Field(default_factory=utc_now)
