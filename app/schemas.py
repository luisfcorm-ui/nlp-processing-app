from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator


class APIModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TextAnalysisRequest(APIModel):
    text: Annotated[str, Field(min_length=3, max_length=200_000)]
    labels: Annotated[list[str], Field(min_length=2, max_length=12)] = Field(
        default_factory=lambda: [
            "queja",
            "felicitación",
            "consulta",
            "solicitud",
            "soporte técnico",
        ]
    )
    summary_sentences: int = Field(default=2, ge=1, le=5)

    @field_validator("text")
    @classmethod
    def clean_text(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("El texto debe contener al menos 3 caracteres útiles")
        return cleaned

    @field_validator("labels")
    @classmethod
    def clean_labels(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for value in values:
            label = value.strip()
            key = label.casefold()
            if label and key not in seen:
                cleaned.append(label)
                seen.add(key)
        if len(cleaned) < 2:
            raise ValueError("Se requieren al menos 2 etiquetas distintas")
        return cleaned


class BatchAnalysisRequest(APIModel):
    items: Annotated[list[TextAnalysisRequest], Field(min_length=1, max_length=100)]


class SentimentResult(APIModel):
    label: str
    confidence: float = Field(ge=0, le=1)
    scores: dict[str, float]
    model: str


class ClassificationResult(APIModel):
    label: str
    confidence: float = Field(ge=0, le=1)
    scores: dict[str, float]
    model: str


class EntityResult(APIModel):
    text: str
    label: str
    label_name: str
    start: int | None = Field(default=None, ge=0)
    end: int | None = Field(default=None, ge=0)
    confidence: float | None = Field(default=None, ge=0, le=1)


class KeywordResult(APIModel):
    text: str
    score: float = Field(ge=0)


class SummaryResult(APIModel):
    text: str
    method: str
    sentence_count: int = Field(ge=1)


class TextMetrics(APIModel):
    characters: int = Field(ge=0)
    words: int = Field(ge=0)
    sentences: int = Field(ge=0)
    chunks_analyzed: int = Field(ge=1)


class AnalysisMetadata(APIModel):
    processing_ms: float = Field(ge=0)
    language: str
    engine: str
    warnings: list[str] = Field(default_factory=list)


class AnalysisResponse(APIModel):
    analysis_id: str
    sentiment: SentimentResult
    classification: ClassificationResult
    entities: list[EntityResult]
    keywords: list[KeywordResult]
    summary: SummaryResult
    metrics: TextMetrics
    metadata: AnalysisMetadata


class BatchAnalysisResponse(APIModel):
    items: list[AnalysisResponse]
    count: int = Field(ge=1)


class HealthResponse(APIModel):
    status: str
    version: str
    model_state: str | None = None


class ModelInfoResponse(APIModel):
    engine: str
    revision: str
    loaded: list[str]
    configured: dict[str, str]
