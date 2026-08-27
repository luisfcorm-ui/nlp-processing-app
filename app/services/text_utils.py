import re
from dataclasses import dataclass

from app.schemas import KeywordResult, SummaryResult

SPANISH_STOPWORDS = {
    "a",
    "al",
    "algo",
    "algunas",
    "algunos",
    "ante",
    "antes",
    "como",
    "con",
    "contra",
    "cual",
    "cuando",
    "de",
    "del",
    "desde",
    "donde",
    "dos",
    "el",
    "ella",
    "ellas",
    "ellos",
    "en",
    "entre",
    "era",
    "erais",
    "eran",
    "eras",
    "eres",
    "es",
    "esa",
    "esas",
    "ese",
    "eso",
    "esos",
    "esta",
    "estaba",
    "estaban",
    "estado",
    "estamos",
    "estan",
    "estar",
    "estas",
    "este",
    "esto",
    "estos",
    "fue",
    "fueron",
    "ha",
    "hace",
    "hacia",
    "han",
    "hasta",
    "hay",
    "la",
    "las",
    "le",
    "les",
    "lo",
    "los",
    "más",
    "me",
    "mi",
    "mis",
    "mucho",
    "muy",
    "ni",
    "no",
    "nos",
    "o",
    "otra",
    "otras",
    "otro",
    "otros",
    "para",
    "pero",
    "poco",
    "por",
    "porque",
    "que",
    "qué",
    "se",
    "sea",
    "ser",
    "si",
    "sin",
    "sobre",
    "son",
    "su",
    "sus",
    "también",
    "te",
    "tiene",
    "todo",
    "tu",
    "tus",
    "un",
    "una",
    "uno",
    "unos",
    "y",
    "ya",
    "yo",
}


@dataclass(frozen=True)
class TextSpan:
    text: str
    start: int
    end: int


def sentence_spans(text: str) -> list[TextSpan]:
    """Split Spanish prose into sentence-like spans while preserving offsets."""

    spans: list[TextSpan] = []
    for match in re.finditer(r"[^.!?…\n]+(?:[.!?…]+|(?=\n|$))", text):
        raw = match.group(0)
        leading = len(raw) - len(raw.lstrip())
        trailing = len(raw) - len(raw.rstrip())
        start = match.start() + leading
        end = match.end() - trailing
        if start < end:
            spans.append(TextSpan(text=text[start:end], start=start, end=end))
    if not spans and text.strip():
        start = len(text) - len(text.lstrip())
        end = len(text.rstrip())
        spans.append(TextSpan(text=text[start:end], start=start, end=end))
    return spans


def _split_long_span(span: TextSpan, max_chars: int) -> list[TextSpan]:
    pieces: list[TextSpan] = []
    cursor = span.start
    while cursor < span.end:
        proposed_end = min(cursor + max_chars, span.end)
        if proposed_end < span.end:
            boundary = span.text.rfind(" ", cursor - span.start, proposed_end - span.start)
            if boundary > cursor - span.start + max_chars // 2:
                proposed_end = span.start + boundary
        raw = span.text[cursor - span.start : proposed_end - span.start]
        leading = len(raw) - len(raw.lstrip())
        trailing = len(raw) - len(raw.rstrip())
        piece_start = cursor + leading
        piece_end = proposed_end - trailing
        if piece_start < piece_end:
            pieces.append(
                TextSpan(
                    span.text[piece_start - span.start : piece_end - span.start],
                    piece_start,
                    piece_end,
                )
            )
        cursor = max(proposed_end, cursor + 1)
        while cursor < span.end and span.text[cursor - span.start].isspace():
            cursor += 1
    return pieces


def chunk_text(text: str, max_chars: int) -> list[TextSpan]:
    sentences: list[TextSpan] = []
    for span in sentence_spans(text):
        sentences.extend(
            _split_long_span(span, max_chars) if len(span.text) > max_chars else [span]
        )

    chunks: list[TextSpan] = []
    current_start: int | None = None
    current_end: int | None = None
    for span in sentences:
        if current_start is None:
            current_start, current_end = span.start, span.end
            continue
        assert current_end is not None
        if span.end - current_start <= max_chars:
            current_end = span.end
        else:
            chunks.append(TextSpan(text[current_start:current_end], current_start, current_end))
            current_start, current_end = span.start, span.end
    if current_start is not None and current_end is not None:
        chunks.append(TextSpan(text[current_start:current_end], current_start, current_end))
    return chunks or [TextSpan(text, 0, len(text))]


def extract_keywords(text: str, limit: int = 10) -> list[KeywordResult]:
    from sklearn.feature_extraction.text import TfidfVectorizer

    documents = [span.text for span in sentence_spans(text)] or [text]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words=list(SPANISH_STOPWORDS),
        ngram_range=(1, 3),
        token_pattern=r"(?u)\b[a-záéíóúüñ][a-záéíóúüñ0-9-]{2,}\b",
        sublinear_tf=True,
        max_features=2_000,
    )
    try:
        matrix = vectorizer.fit_transform(documents)
    except ValueError:
        return []

    features = vectorizer.get_feature_names_out()
    mean_scores = matrix.mean(axis=0).A1
    ranked = sorted(
        ((features[i], float(score)) for i, score in enumerate(mean_scores)),
        key=lambda item: item[1] * (1 + 0.08 * item[0].count(" ")),
        reverse=True,
    )

    selected: list[KeywordResult] = []
    for phrase, score in ranked:
        if any(phrase in item.text or item.text in phrase for item in selected):
            continue
        selected.append(KeywordResult(text=phrase, score=round(score, 4)))
        if len(selected) == limit:
            break
    return selected


def extractive_summary(text: str, sentence_count: int) -> SummaryResult:
    from sklearn.feature_extraction.text import TfidfVectorizer

    sentences = sentence_spans(text)
    if not sentences:
        return SummaryResult(text=text, method="extractive-tfidf", sentence_count=1)
    if len(sentences) <= sentence_count:
        return SummaryResult(
            text=" ".join(item.text for item in sentences),
            method="extractive-tfidf",
            sentence_count=len(sentences),
        )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words=list(SPANISH_STOPWORDS),
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b\w[\w-]+\b",
        sublinear_tf=True,
    )
    try:
        matrix = vectorizer.fit_transform([item.text for item in sentences])
        scores = matrix.sum(axis=1).A1
    except ValueError:
        scores = [len(item.text.split()) for item in sentences]

    ranked_indices = sorted(range(len(sentences)), key=lambda i: float(scores[i]), reverse=True)
    chosen = sorted(ranked_indices[:sentence_count])
    summary_text = " ".join(sentences[index].text for index in chosen)
    return SummaryResult(
        text=summary_text,
        method="extractive-tfidf",
        sentence_count=len(chosen),
    )
