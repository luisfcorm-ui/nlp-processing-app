from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

APP_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="NLP_",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "NLP Processing App"
    version: str = "2.0.0"
    environment: str = "development"
    log_level: str = "INFO"

    max_text_chars: int = Field(default=20_000, ge=500, le=200_000)
    max_batch_size: int = Field(default=16, ge=1, le=100)
    chunk_chars: int = Field(default=360, ge=120, le=1_500)
    model_batch_size: int = Field(default=8, ge=1, le=64)
    device: str = "auto"

    sentiment_model: str = "pysentimiento/robertuito-sentiment-analysis"
    ner_model: str = "pysentimiento/robertuito-ner"
    classification_model: str = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
    model_revision: str = "main"
    default_labels_csv: str = "queja,felicitación,consulta,solicitud,soporte técnico"
    hypothesis_template: str = "La intención de este mensaje es {}."

    cors_origins_csv: str = ""

    @property
    def default_labels(self) -> list[str]:
        return [item.strip() for item in self.default_labels_csv.split(",") if item.strip()]

    @property
    def cors_origins(self) -> list[str]:
        return [item.strip() for item in self.cors_origins_csv.split(",") if item.strip()]

    @property
    def templates_dir(self) -> Path:
        return APP_DIR / "templates"

    @property
    def static_dir(self) -> Path:
        return APP_DIR / "static"


@lru_cache
def get_settings() -> Settings:
    return Settings()
