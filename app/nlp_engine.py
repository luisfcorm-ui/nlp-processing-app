import re
from collections import Counter
from textblob import TextBlob
from rake_nltk import Rake
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer

POSITIVE_HINTS = {"excellent", "great", "good", "happy", "love", "amazing", "recommend", "perfect"}
NEGATIVE_HINTS = {"bad", "terrible", "poor", "hate", "awful", "problem", "delay", "worse"}


def simple_classification(text: str) -> str:
    lower = text.lower()
    pos = sum(1 for w in POSITIVE_HINTS if w in lower)
    neg = sum(1 for w in NEGATIVE_HINTS if w in lower)
    if pos > neg:
        return "positive_feedback"
    if neg > pos:
        return "negative_feedback"
    return "neutral_statement"


def extract_entities_like(text: str):
    candidates = re.findall(r"\b[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)*\b", text)
    freq = Counter(candidates)
    return [{"text": k, "count": v} for k, v in freq.most_common(10)]


def summarize_text(text: str, sentence_count: int = 2) -> str:
    try:
        parser = PlaintextParser.from_string(text, Tokenizer("english"))
        summarizer = LsaSummarizer()
        summary = summarizer(parser.document, sentence_count)
        output = " ".join(str(s) for s in summary)
        return output if output else text[:280]
    except Exception:
        return text[:280]


def extract_keywords(text: str):
    try:
        rake = Rake()
        rake.extract_keywords_from_text(text)
        phrases = rake.get_ranked_phrases()[:10]
        return phrases
    except Exception:
        words = re.findall(r"\b\w{5,}\b", text.lower())
        return [w for w, _ in Counter(words).most_common(10)]


def analyze_text(text: str):
    blob = TextBlob(text)
    sentiment_polarity = round(blob.sentiment.polarity, 3)
    sentiment_subjectivity = round(blob.sentiment.subjectivity, 3)
    return {
        "sentiment": {
            "polarity": sentiment_polarity,
            "subjectivity": sentiment_subjectivity,
            "label": "positive" if sentiment_polarity > 0.1 else "negative" if sentiment_polarity < -0.1 else "neutral"
        },
        "classification": simple_classification(text),
        "summary": summarize_text(text),
        "keywords": extract_keywords(text),
        "entities_like": extract_entities_like(text),
        "length": {
            "characters": len(text),
            "words": len(text.split())
        }
    }
