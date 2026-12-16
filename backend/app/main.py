"""FastAPI application: uvicorn app.main:app (from backend/)."""
import logging

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from . import exceptions as exc
from .config import Settings
from .prediction.predict import load_model, predict_traffic
from .schemas.common import Prediction
from .schemas.route import CandidateRoute, RouteRequest
from .services import find_routes
from .api import monitoring as api_monitoring, optimizer as api_optimizer, routes as api_routes

logging.basicConfig(level=Settings().log_level)
app = FastAPI(title="Q-Route", version="2.0")
app.include_router(api_routes.router)
app.include_router(api_optimizer.router)
app.include_router(api_monitoring.router)
STATUS = {exc.InvalidCoordinateError: 422, exc.DataValidationError: 422, exc.NoRouteError: 404,
          exc.ModelNotFoundError: 503, exc.InsufficientDataError: 503, exc.NetworkUnavailableError: 503}


@app.exception_handler(exc.QRouteError)
def handle(_: Request, error: exc.QRouteError) -> JSONResponse:
    return JSONResponse(status_code=STATUS.get(type(error), 500),
                        content={"error": type(error).__name__, "detail": str(error)})


@app.get("/health")
def health() -> dict:
    model = (Settings().model_dir / "LATEST").exists()
    return {"status": "ok", "model_available": model, "live_traffic": False}


@app.post("/routes", response_model=list[CandidateRoute])
def routes(request: RouteRequest) -> list[CandidateRoute]:
    return find_routes(request)


@app.get("/predictions", response_model=list[Prediction])
def predictions(history_file: str = Query(description="file name in datasets/processed"),
                road_id: list[str] | None = Query(None)) -> list[Prediction]:
    directory = Settings().processed_dir.resolve()
    path = (directory / history_file).resolve()
    if path.parent != directory or not path.is_file():
        raise HTTPException(404, "processed history file not found")
    load_model()
    return predict_traffic(path, road_id)
