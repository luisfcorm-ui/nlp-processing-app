from app.services.text_utils import chunk_text, extract_keywords, extractive_summary, sentence_spans


def test_sentence_spans_preserve_original_offsets():
    text = "  Primera frase. Segunda pregunta?\nTercera frase.  "
    spans = sentence_spans(text)

    assert [span.text for span in spans] == [
        "Primera frase.",
        "Segunda pregunta?",
        "Tercera frase.",
    ]
    assert all(text[span.start : span.end] == span.text for span in spans)


def test_chunking_preserves_offsets_and_limits():
    text = "Uno dos tres cuatro cinco seis siete ocho nueve diez. " * 5
    chunks = chunk_text(text, max_chars=80)

    assert len(chunks) > 1
    assert all(text[chunk.start : chunk.end] == chunk.text for chunk in chunks)
    assert all(len(chunk.text) <= 80 for chunk in chunks)


def test_long_sentence_is_split_on_word_boundary():
    text = "palabra " * 80
    chunks = chunk_text(text.strip(), max_chars=120)

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 120 for chunk in chunks)
    assert all(not chunk.text.startswith(" ") and not chunk.text.endswith(" ") for chunk in chunks)


def test_keywords_remove_common_spanish_stopwords():
    text = (
        "La inteligencia artificial ayuda a analizar documentos. "
        "La inteligencia artificial también clasifica textos empresariales."
    )
    keywords = extract_keywords(text)

    assert keywords
    assert any("inteligencia artificial" in item.text for item in keywords)
    assert all(item.text not in {"la", "a", "también"} for item in keywords)


def test_summary_selects_requested_sentences_in_original_order():
    text = (
        "El cielo está despejado. "
        "La inteligencia artificial procesa grandes colecciones de documentos empresariales. "
        "Mañana será martes. "
        "Los modelos contextuales detectan relaciones complejas entre palabras y conceptos."
    )
    summary = extractive_summary(text, sentence_count=2)

    assert summary.sentence_count == 2
    assert summary.method == "extractive-tfidf"
    selected_positions = [text.index(sentence.strip()) for sentence in summary.text.split(". ")]
    assert selected_positions == sorted(selected_positions)
