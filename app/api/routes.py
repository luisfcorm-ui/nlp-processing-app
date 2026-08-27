from fastapi import APIRouter, HTTPException, Request, status

from app.config import Settings
from app.schemas import (
    AnalysisResponse,
    BatchAnalysisRequest,
    BatchAnalysisResponse,
    HealthResponse,
    ModelInfoResponse,
    TextAnalysisRequest,
)
from app.services.engine import ModelUnavailableError, NLPEngine

router = APIRouter()


def _engine(request: Request) -> NLPEngine:
    return request.app.state.engine


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def _run_analysis(engine: NLPEngine, payload: TextAnalysisRequest) -> AnalysisResponse:
    try:
        return engine.analyze(payload)
    except ModelUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc


@router.get("/health/live", response_model=HealthResponse, tags=["health"])
def live(request: Request) -> HealthResponse:
    settings = _settings(request)
    return HealthResponse(status="ok", version=settings.version)


@router.get("/health/ready", response_model=HealthResponse, tags=["health"])
def ready(request: Request) -> HealthResponse:
    settings = _settings(request)
    engine = _engine(request)
    return HealthResponse(status="ready", version=settings.version, model_state=engine.model_state)


@router.get("/api/v1/models", response_model=ModelInfoResponse, tags=["models"])
def models(request: Request) -> ModelInfoResponse:
    return _engine(request).model_info()


@router.post("/api/v1/analyze", response_model=AnalysisResponse, tags=["analysis"])
def analyze(request: Request, payload: TextAnalysisRequest) -> AnalysisResponse:
    settings = _settings(request)
    if len(payload.text) > settings.max_text_chars:
        raise HTTPException(
            status_code=422,
            detail=f"El texto supera el límite de {settings.max_text_chars} caracteres",
        )
    return _run_analysis(_engine(request), payload)


@router.post("/api/analyze", response_model=AnalysisResponse, tags=["compatibility"])
def analyze_compatibility(request: Request, payload: TextAnalysisRequest) -> AnalysisResponse:
    """Compatibility alias for clients of the original API."""

    return analyze(request, payload)


@router.post("/api/v1/analyze/batch", response_model=BatchAnalysisResponse, tags=["analysis"])
def analyze_batch(request: Request, payload: BatchAnalysisRequest) -> BatchAnalysisResponse:
    settings = _settings(request)
    if len(payload.items) > settings.max_batch_size:
        raise HTTPException(
            status_code=422,
            detail=f"El lote supera el límite de {settings.max_batch_size} textos",
        )
    engine = _engine(request)
    results = [_run_analysis(engine, item) for item in payload.items]
    return BatchAnalysisResponse(items=results, count=len(results))
