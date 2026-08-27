import logging
import re
import threading
from collections.abc import Sequence
from time import perf_counter
from typing import Any, Protocol
from uuid import uuid4

from app.config import Settings
from app.schemas import (
    AnalysisMetadata,
    AnalysisResponse,
    ClassificationResult,
    EntityResult,
    ModelInfoResponse,
    SentimentResult,
    TextAnalysisRequest,
    TextMetrics,
)
from app.services.text_utils import (
    TextSpan,
    chunk_text,
    extract_keywords,
    extractive_summary,
    sentence_spans,
)

logger = logging.getLogger(__name__)

SENTIMENT_LABELS = {"POS": "positivo", "NEG": "negativo", "NEU": "neutral"}
ENTITY_LABELS = {
    "PER": "persona",
    "ORG": "organización",
    "LOC": "lugar",
    "GROUP": "grupo",
    "EVENT": "evento",
    "PROD": "producto",
    "TIME": "tiempo",
    "TITLE": "título",
    "USER": "usuario",
    "OTHER": "otro",
}


class ModelUnavailableError(RuntimeError):
    """Raised when a configured ML model cannot be loaded or executed."""


class NLPEngine(Protocol):
    @property
    def model_state(self) -> str: ...

    def model_info(self) -> ModelInfoResponse: ...

    def analyze(self, payload: TextAnalysisRequest) -> AnalysisResponse: ...


class TransformerNLPEngine:
    """Spanish NLP engine with lazy-loaded Transformer models."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._models: dict[str, Any] = {}
        self._load_lock = threading.RLock()
        self._sentiment_lock = threading.Lock()
        self._ner_lock = threading.Lock()
        self._classification_lock = threading.Lock()

    @property
    def model_state(self) -> str:
        return "warm" if len(self._models) == 3 else "cold"

    def model_info(self) -> ModelInfoResponse:
        return ModelInfoResponse(
            engine="transformers+pysentimiento",
            revision=self.settings.model_revision,
            loaded=sorted(self._models),
            configured={
                "sentiment": self.settings.sentiment_model,
                "entities": self.settings.ner_model,
                "classification": self.settings.classification_model,
                "summary": "extractive-tfidf",
                "keywords": "tfidf-ngram",
            },
        )

    def _get_pysentimiento_analyzer(self, task: str, model_name: str) -> Any:
        with self._load_lock:
            if task in self._models:
                return self._models[task]
            try:
                from pysentimiento import create_analyzer

                analyzer = create_analyzer(
                    task=task,
                    lang="es",
                    model_name=model_name,
                    batch_size=self.settings.model_batch_size,
                )
            except Exception as exc:
                logger.exception("No se pudo cargar el modelo de %s", task)
                raise ModelUnavailableError(
                    f"El modelo de {task} no está disponible. "
                    "Revisa la instalación ML y la conectividad."
                ) from exc
            self._models[task] = analyzer
            return analyzer

    def _resolve_device(self) -> int | str:
        if self.settings.device != "auto":
            return -1 if self.settings.device == "cpu" else self.settings.device
        try:
            import torch

            if torch.cuda.is_available():
                return 0
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return -1

    def _get_classifier(self) -> Any:
        task = "classification"
        with self._load_lock:
            if task in self._models:
                return self._models[task]
            try:
                from transformers import pipeline

                classifier = pipeline(
                    "zero-shot-classification",
                    model=self.settings.classification_model,
                    revision=self.settings.model_revision,
                    device=self._resolve_device(),
                )
            except Exception as exc:
                logger.exception("No se pudo cargar el modelo de clasificación")
                raise ModelUnavailableError(
                    "El modelo de clasificación no está disponible. "
                    "Revisa la instalación ML y la conectividad."
                ) from exc
            self._models[task] = classifier
            return classifier

    @staticmethod
    def _normalize_outputs(outputs: Any) -> list[Any]:
        return outputs if isinstance(outputs, list) else [outputs]

    def _analyze_sentiment(self, chunks: Sequence[TextSpan]) -> SentimentResult:
        analyzer = self._get_pysentimiento_analyzer("sentiment", self.settings.sentiment_model)
        with self._sentiment_lock:
            try:
                outputs = self._normalize_outputs(analyzer.predict([item.text for item in chunks]))
            except Exception as exc:
                logger.exception("Falló la inferencia de sentimiento")
                raise ModelUnavailableError("Falló el análisis de sentimiento") from exc

        totals = {"positivo": 0.0, "negativo": 0.0, "neutral": 0.0}
        total_weight = 0
        for chunk, output in zip(chunks, outputs, strict=True):
            weight = max(len(chunk.text), 1)
            total_weight += weight
            for raw_label, score in output.probas.items():
                label = SENTIMENT_LABELS.get(str(raw_label).upper(), str(raw_label).lower())
                totals[label] = totals.get(label, 0.0) + float(score) * weight
        scores = {label: round(score / total_weight, 4) for label, score in totals.items()}
        label = max(scores, key=scores.get)
        return SentimentResult(
            label=label,
            confidence=scores[label],
            scores=scores,
            model=self.settings.sentiment_model,
        )

    def _classify(self, chunks: Sequence[TextSpan], labels: list[str]) -> ClassificationResult:
        classifier = self._get_classifier()
        totals = {label: 0.0 for label in labels}
        total_weight = 0
        with self._classification_lock:
            try:
                for chunk in chunks:
                    result = classifier(
                        chunk.text,
                        candidate_labels=labels,
                        hypothesis_template=self.settings.hypothesis_template,
                        multi_label=False,
                        truncation=True,
                    )
                    weight = max(len(chunk.text), 1)
                    total_weight += weight
                    for label, score in zip(result["labels"], result["scores"], strict=True):
                        totals[str(label)] += float(score) * weight
            except Exception as exc:
                logger.exception("Falló la inferencia de clasificación")
                raise ModelUnavailableError("Falló la clasificación temática") from exc

        scores = {label: round(score / total_weight, 4) for label, score in totals.items()}
        label = max(scores, key=scores.get)
        return ClassificationResult(
            label=label,
            confidence=scores[label],
            scores=dict(sorted(scores.items(), key=lambda item: item[1], reverse=True)),
            model=self.settings.classification_model,
        )

    @staticmethod
    def _locate_entity(
        chunk: TextSpan, entity_text: str, cursor: int = 0
    ) -> tuple[int | None, int | None]:
        relative = chunk.text.casefold().find(entity_text.casefold(), cursor)
        if relative < 0:
            relative = chunk.text.casefold().find(entity_text.casefold())
        if relative < 0:
            return None, None
        start = chunk.start + relative
        return start, start + len(entity_text)

    def _extract_entities(self, chunks: Sequence[TextSpan]) -> list[EntityResult]:
        analyzer = self._get_pysentimiento_analyzer("ner", self.settings.ner_model)
        with self._ner_lock:
            try:
                outputs = self._normalize_outputs(analyzer.predict([item.text for item in chunks]))
            except Exception as exc:
                logger.exception("Falló la inferencia de entidades")
                raise ModelUnavailableError("Falló el reconocimiento de entidades") from exc

        entities: list[EntityResult] = []
        seen: set[tuple[str, str, int | None]] = set()
        for chunk, output in zip(chunks, outputs, strict=True):
            cursor = 0
            for raw in output.entities or []:
                entity_text = str(raw["text"]).strip()
                label = str(raw["type"]).upper()
                start, end = self._locate_entity(chunk, entity_text, cursor)
                if start is not None:
                    cursor = max(start - chunk.start + len(entity_text), cursor)
                key = (entity_text.casefold(), label, start)
                if not entity_text or key in seen:
                    continue
                seen.add(key)
                entities.append(
                    EntityResult(
                        text=entity_text,
                        label=label,
                        label_name=ENTITY_LABELS.get(label, "otro"),
                        start=start,
                        end=end,
                        confidence=None,
                    )
                )
        return entities

    def analyze(self, payload: TextAnalysisRequest) -> AnalysisResponse:
        started = perf_counter()
        chunks = chunk_text(payload.text, self.settings.chunk_chars)
        warnings: list[str] = []
        if len(chunks) > 1:
            warnings.append(
                f"El texto se dividió en {len(chunks)} fragmentos y los resultados se agregaron."
            )

        sentiment = self._analyze_sentiment(chunks)
        classification = self._classify(chunks, payload.labels)
        entities = self._extract_entities(chunks)
        keywords = extract_keywords(payload.text)
        summary = extractive_summary(payload.text, payload.summary_sentences)
        elapsed_ms = round((perf_counter() - started) * 1_000, 2)

        return AnalysisResponse(
            analysis_id=str(uuid4()),
            sentiment=sentiment,
            classification=classification,
            entities=entities,
            keywords=keywords,
            summary=summary,
            metrics=TextMetrics(
                characters=len(payload.text),
                words=len(re.findall(r"(?u)\b\w+\b", payload.text)),
                sentences=len(sentence_spans(payload.text)),
                chunks_analyzed=len(chunks),
            ),
            metadata=AnalysisMetadata(
                processing_ms=elapsed_ms,
                language="es",
                engine="transformers+pysentimiento",
                warnings=warnings,
            ),
        )
