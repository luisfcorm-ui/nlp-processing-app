import sys
from types import ModuleType, SimpleNamespace

from app.config import Settings
from app.services.engine import TransformerNLPEngine
from app.services.text_utils import chunk_text


class FakeSentimentAnalyzer:
    def predict(self, texts):
        return [SimpleNamespace(probas={"POS": 0.8, "NEU": 0.15, "NEG": 0.05}) for _ in texts]


class FakeNerAnalyzer:
    def predict(self, texts):
        outputs = []
        for text in texts:
            entities = []
            if "OpenAI" in text:
                entities.append({"text": "OpenAI", "type": "ORG", "start": 0, "end": 6})
            if "México" in text:
                entities.append({"text": "México", "type": "LOC", "start": 0, "end": 6})
            outputs.append(SimpleNamespace(entities=entities))
        return outputs[0] if len(outputs) == 1 else outputs


class FakeClassifier:
    def __call__(self, text, candidate_labels, **kwargs):
        del text, kwargs
        scores = [0.75] + [0.25 / (len(candidate_labels) - 1)] * (len(candidate_labels) - 1)
        return {"labels": candidate_labels, "scores": scores}


def test_pysentimiento_loader_uses_arguments_supported_by_ner(monkeypatch):
    captured = {}
    module = ModuleType("pysentimiento")

    def create_analyzer(**kwargs):
        captured.update(kwargs)
        return object()

    module.create_analyzer = create_analyzer
    monkeypatch.setitem(sys.modules, "pysentimiento", module)
    engine = TransformerNLPEngine(Settings())

    engine._get_pysentimiento_analyzer("ner", "fake-ner")

    assert captured["task"] == "ner"
    assert captured["model_name"] == "fake-ner"
    assert "compile" not in captured


def test_sentiment_is_aggregated_with_confidence(monkeypatch):
    engine = TransformerNLPEngine(Settings(chunk_chars=120))
    monkeypatch.setattr(engine, "_get_pysentimiento_analyzer", lambda *_: FakeSentimentAnalyzer())
    chunks = chunk_text("Una frase excelente. Otra frase también positiva.", 120)

    result = engine._analyze_sentiment(chunks)

    assert result.label == "positivo"
    assert result.confidence == 0.8
    assert result.scores["negativo"] == 0.05


def test_ner_detects_mixed_case_brand_and_preserves_offsets(monkeypatch):
    text = "OpenAI abrió una oficina nueva en México."
    engine = TransformerNLPEngine(Settings(chunk_chars=120))
    monkeypatch.setattr(engine, "_get_pysentimiento_analyzer", lambda *_: FakeNerAnalyzer())

    entities = engine._extract_entities(chunk_text(text, 120))

    assert [(item.text, item.label) for item in entities] == [("OpenAI", "ORG"), ("México", "LOC")]
    assert text[entities[0].start : entities[0].end] == "OpenAI"
    assert text[entities[1].start : entities[1].end] == "México"


def test_zero_shot_classification_uses_request_labels(monkeypatch):
    engine = TransformerNLPEngine(Settings(chunk_chars=120))
    monkeypatch.setattr(engine, "_get_classifier", lambda: FakeClassifier())

    result = engine._classify(
        chunk_text("Necesito ayuda con mi cuenta.", 120), ["soporte", "venta"]
    )

    assert result.label == "soporte"
    assert result.confidence == 0.75
