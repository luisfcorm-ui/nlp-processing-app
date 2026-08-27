import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.api.routes import router
from app.config import Settings, get_settings
from app.services.engine import NLPEngine, TransformerNLPEngine

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, engine: NLPEngine | None = None) -> FastAPI:
    app_settings = settings or get_settings()
    logging.basicConfig(
        level=getattr(logging, app_settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        logger.info("Iniciando %s %s", app_settings.app_name, app_settings.version)
        yield
        logger.info("Deteniendo %s", app_settings.app_name)

    app = FastAPI(
        title=app_settings.app_name,
        version=app_settings.version,
        description="API de PNL en español con modelos Transformer y resultados trazables.",
        lifespan=lifespan,
    )
    app.state.settings = app_settings
    app.state.engine = engine or TransformerNLPEngine(app_settings)

    if app_settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=app_settings.cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )

    app.mount("/static", StaticFiles(directory=app_settings.static_dir), name="static")
    templates = Jinja2Templates(directory=app_settings.templates_dir)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "version": app_settings.version,
                "max_text_chars": app_settings.max_text_chars,
                "default_labels": ", ".join(app_settings.default_labels),
            },
        )

    app.include_router(router)
    return app


app = create_app()
