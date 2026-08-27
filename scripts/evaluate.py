#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings  # noqa: E402
from app.schemas import TextAnalysisRequest  # noqa: E402
from app.services.engine import ModelUnavailableError, TransformerNLPEngine  # noqa: E402


def load_records(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSON inválido en la línea {line_number}") from exc
            required = {"text", "sentiment", "classification", "labels"}
            if missing := required - record.keys():
                raise ValueError(f"Faltan {sorted(missing)} en la línea {line_number}")
            records.append(record)
    if not records:
        raise ValueError("El archivo de evaluación está vacío")
    return records


def metric_block(expected: list[str], predicted: list[str]) -> dict:
    return {
        "accuracy": round(accuracy_score(expected, predicted), 4),
        "macro_f1": round(f1_score(expected, predicted, average="macro", zero_division=0), 4),
        "report": classification_report(expected, predicted, output_dict=True, zero_division=0),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evalúa sentimiento y clasificación con un JSONL.")
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()

    try:
        records = load_records(args.dataset)
        engine = TransformerNLPEngine(get_settings())
        sentiment_expected: list[str] = []
        sentiment_predicted: list[str] = []
        class_expected: list[str] = []
        class_predicted: list[str] = []

        for index, record in enumerate(records, start=1):
            result = engine.analyze(
                TextAnalysisRequest(text=record["text"], labels=record["labels"])
            )
            sentiment_expected.append(record["sentiment"])
            sentiment_predicted.append(result.sentiment.label)
            class_expected.append(record["classification"])
            class_predicted.append(result.classification.label)
            progress = (
                f"[{index}/{len(records)}] {result.sentiment.label} · {result.classification.label}"
            )
            print(
                progress,
                file=sys.stderr,
            )

        output = {
            "records": len(records),
            "sentiment": metric_block(sentiment_expected, sentiment_predicted),
            "classification": metric_block(class_expected, class_predicted),
            "models": engine.model_info().model_dump(),
        }
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, ModelUnavailableError) as exc:
        print(f"Error de evaluación: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
