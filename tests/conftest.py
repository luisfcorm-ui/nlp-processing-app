from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.schemas import (
    AnalysisMetadata,
    AnalysisResponse,
    ClassificationResult,
    EntityResult,
    KeywordResult,
    ModelInfoResponse,
    SentimentResult,
    SummaryResult,
    TextAnalysisRequest,
    TextMetrics,
)


class FakeEngine:
    model_state = "warm"

    def model_info(self) -> ModelInfoResponse:
        return ModelInfoResponse(
            engine="fake-test-engine",
            revision="test",
            loaded=["sentiment", "ner", "classification"],
            configured={"sentiment": "fake", "entities": "fake", "classification": "fake"},
        )

    def analyze(self, payload: TextAnalysisRequest) -> AnalysisResponse:
        return AnalysisResponse(
            analysis_id="00000000-0000-4000-8000-000000000000",
            sentiment=SentimentResult(
                label="positivo",
                confidence=0.91,
                scores={"positivo": 0.91, "neutral": 0.07, "negativo": 0.02},
                model="fake-sentiment",
            ),
            classification=ClassificationResult(
                label=payload.labels[0],
                confidence=0.82,
                scores={payload.labels[0]: 0.82, payload.labels[1]: 0.18},
                model="fake-classifier",
            ),
            entities=[
                EntityResult(
                    text="OpenAI",
                    label="ORG",
                    label_name="organización",
                    start=0,
                    end=6,
                )
            ],
            keywords=[KeywordResult(text="modelo contextual", score=0.75)],
            summary=SummaryResult(
                text=payload.text,
                method="extractive-tfidf",
                sentence_count=1,
            ),
            metrics=TextMetrics(
                characters=len(payload.text),
                words=len(payload.text.split()),
                sentences=1,
                chunks_analyzed=1,
            ),
            metadata=AnalysisMetadata(
                processing_ms=12.5,
                language="es",
                engine="fake-test-engine",
            ),
        )


@pytest.fixture
def settings() -> Settings:
    return Settings(max_batch_size=2, max_text_chars=1_000)


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings=settings, engine=FakeEngine())) as test_client:
        yield test_client
